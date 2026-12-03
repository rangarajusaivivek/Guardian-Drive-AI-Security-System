"""Reproduce the numbers in docs/RESULTS.md.

    python benchmarks/run_results.py            # everything (~4 minutes)
    python benchmarks/run_results.py --quick    # fewer repetitions

Three groups of measurements:

  1. AI performance on real video (OpenCV's public pedestrian sample `vtest.avi`,
     downloaded on first run): detector latency, tracker ID stability,
     end-to-end pipeline cost per frame.
  2. Hardware-in-the-loop scenarios: the full Guardian stack running in real
     time with the *real* Pi GPIO driver code on gpiozero's simulated pins and an
     emulated HC-SR04. Wheel outputs are read back from the pins.
  3. Anomaly-model evaluation on synthetic activity data.

Outputs: docs/RESULTS.md, benchmarks/results/results.json,
benchmarks/results/pin_trace.csv, docs/images/pin_trace.png
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics as st
import subprocess
import sys
import tempfile
import time
import urllib.request
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from guardian_drive.config import Config, ZoneConfig  # noqa: E402

VIDEO_URL = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/vtest.avi"
OUT = ROOT / "benchmarks" / "results"
DOCS = ROOT / "docs"
ZONE = [[0.55, 0.40], [0.97, 0.40], [0.97, 0.97], [0.55, 0.97]]


def summarize(xs: list[float], unit: str = "ms", nd: int = 1) -> dict:
    xs = sorted(xs)
    p95 = xs[min(len(xs) - 1, int(round(0.95 * (len(xs) - 1))))]
    return {"n": len(xs), "mean": round(st.mean(xs), nd), "median": round(st.median(xs), nd),
            "p95": round(p95, nd), "min": round(xs[0], nd), "max": round(xs[-1], nd), "unit": unit}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ============================================================================ 1. AI on real video
def get_video() -> Path:
    p = ROOT / "benchmarks" / "data" / "vtest.avi"
    if not p.is_file():
        p.parent.mkdir(parents=True, exist_ok=True)
        log(f"downloading {VIDEO_URL}")
        urllib.request.urlretrieve(VIDEO_URL, p)
    return p


def video_frames(path: Path, n: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    frames = []
    while len(frames) < n:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.resize(f, (640, 480)))
    return frames


def bench_ai(frames: list[np.ndarray], threads: int) -> dict:
    from guardian_drive.vision import TFLiteDetector, Tracker

    model = ROOT / "models" / "ssd_mobilenet_v2_coco_quant_postprocess.tflite"
    labels = ROOT / "models" / "coco_labels.txt"
    if not model.is_file():
        raise SystemExit("Model missing - run: guardian-drive download-model")
    det = TFLiteDetector(model, labels, 0.5, threads, None)
    for f in frames[:10]:
        det.detect(f)
    lat, counts = [], []
    for f in frames:
        d = det.detect(f)
        lat.append(det.last_ms)
        counts.append(sum(1 for x in d if x.label == "person" and x.score >= 0.5))
    res = {"detector_latency": summarize(lat), "persons_per_frame_mean": round(st.mean(counts), 2)}

    # Tracker stability: same detections, with and without confidence hysteresis.
    watch = ["person"]
    det.watch = set(watch)
    churn = {}
    for name, keep, tracker in [("baseline", 0.5, Tracker(0.25, 0.15, 8, 2, 0.0)),
                                ("hysteresis", 0.35, Tracker(new_track_confidence=0.5))]:
        det.keep_confidence = keep
        t = 0.0
        for i, f in enumerate(frames):
            t += 0.1
            if i % 2:
                continue
            tracker.update(det.detect(f), t)
        churn[name] = tracker.total_created
    res["track_ids"] = churn
    res["track_id_reduction_pct"] = round(100 * (churn["baseline"] - churn["hysteresis"]) / churn["baseline"], 1)
    return res


def bench_pipeline(frames: list[np.ndarray], threads: int) -> dict:
    from guardian_drive.hardware import SimDistance, SimMotors
    from guardian_drive.pipeline import Guardian

    class FileCamera:
        name = "file"

        def stop(self):
            pass

    with tempfile.TemporaryDirectory() as tmp:
        cfg = Config()
        cfg.base_dir = ROOT
        cfg.system.data_dir = tmp
        cfg.detector.threads = threads
        cfg.anomaly.enabled = True
        cfg.threats.zones = [ZoneConfig("Entrance", [[0.03, 0.5], [0.42, 0.5], [0.42, 0.97], [0.03, 0.97]])]
        g = Guardian(cfg, camera=FileCamera(), motors=SimMotors(), distance=SimDistance(), real_hardware=False)
        alerts = []
        g.alert_listeners.append(lambda t, e: alerts.append(t.kind))
        for f in frames[:10]:
            g.process(f)
        ms = []
        t = time.time()
        for i, f in enumerate(frames):
            t0 = time.perf_counter()
            g.process(f, now=t + i * 0.05)
            ms.append((time.perf_counter() - t0) * 1000)
        g.drive.close()
        g.store.close()
    s = summarize(ms)
    return {"pipeline_ms_per_frame": s, "max_fps": round(1000 / s["mean"], 1),
            "every_n_frames": cfg.detector.every_n_frames, "alerts_raised": len(alerts)}


# ============================================================================ 2. HIL scenarios
class Rig:
    """Full Guardian on mock GPIO + emulated ultrasonic + synthetic camera."""

    def __init__(self, tmp: str, **threat_overrides) -> None:
        from guardian_drive.hardware import GpioMotors, SyntheticCamera, UltrasonicDistance
        from guardian_drive.hil import MockHardware
        from guardian_drive.pipeline import Guardian

        cfg = Config()
        cfg.base_dir = Path(tmp)
        cfg.system.data_dir = str(Path(tmp) / "data")
        cfg.detector.backend = "simulated"
        cfg.threats.quiet_start = cfg.threats.quiet_end = "00:00"  # disable night bonus: daytime rules
        cfg.threats.alert_cooldown_seconds = 1
        cfg.threats.zones = [ZoneConfig("Front door", ZONE)]
        cfg.anomaly.enabled = False
        cfg.care.enabled = threat_overrides.pop("care", False)
        cfg.care.down_seconds = threat_overrides.pop("down_seconds", cfg.care.down_seconds)
        cfg.evidence.clips = threat_overrides.pop("clips", False)
        for k, v in threat_overrides.items():
            if k == "zones":
                cfg.threats.zones = v
            elif hasattr(cfg.drive, k):
                setattr(cfg.drive, k, v)
            else:
                setattr(cfg.threats, k, v)
        self.cfg = cfg
        self.hw = MockHardware(cfg)
        self.cam = SyntheticCamera(cfg.camera.width, cfg.camera.height, cfg.camera.fps,
                                   seed=7, auto_spawn=False).start()
        self.g = Guardian(cfg, camera=self.cam, motors=GpioMotors(cfg.drive),
                          distance=UltrasonicDistance(cfg.drive.ultrasonic_trigger, cfg.drive.ultrasonic_echo),
                          real_hardware=True, hil=self.hw).start()
        self.alerts: list[tuple[float, object]] = []
        self.g.alert_listeners.append(lambda t, e: self.alerts.append((time.monotonic(), t)))
        time.sleep(1.0)

    def wait_alert(self, kind: str, since: float, timeout: float) -> float | None:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            for ts, t in list(self.alerts):
                if ts >= since and t.kind == kind:
                    return ts
            time.sleep(0.005)
        return None

    def wait_wheels(self, pred, timeout: float) -> float | None:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if pred(self.hw.wheel_outputs()):
                return time.monotonic()
            time.sleep(0.001)
        return None

    def reset_scene(self, settle: float = 2.0) -> None:
        self.cam.clear()
        time.sleep(settle)  # let tracks expire

    def close(self) -> None:
        self.g.stop()


def scenario_zone(n: int) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        rig = Rig(tmp)
        lat, missed = [], 0
        for _ in range(n):
            rig.reset_scene()
            t0 = time.monotonic()
            rig.cam.spawn_person(linger=30, x_view=0.75)
            ts = rig.wait_alert("zone_intrusion", t0, 5)
            if ts is None:
                missed += 1
            else:
                lat.append((ts - t0) * 1000)
        rig.close()
    return {"time_to_alert": summarize(lat), "detected": f"{n - missed}/{n}"}


def scenario_loiter(n: int, loiter_s: float) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        rig = Rig(tmp, loiter_seconds=loiter_s, zones=[])
        lat = []
        for _ in range(n):
            rig.reset_scene()
            t0 = time.monotonic()
            rig.cam.spawn_person(linger=60, x_view=0.3)
            ts = rig.wait_alert("loitering", t0, loiter_s + 6)
            if ts is not None:
                lat.append(ts - t0)
        rig.close()
    return {"loiter_seconds": loiter_s, "time_to_alert_s": summarize(lat, "s", 2), "detected": f"{len(lat)}/{n}"}


def scenario_false_alarms(walkers: int) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        rig = Rig(tmp, zones=[])
        t0 = time.monotonic()
        for _ in range(walkers):
            rig.cam.spawn_person(linger=0)
            time.sleep(5)
        time.sleep(6)
        alerts = [t.kind for ts, t in rig.alerts if ts >= t0]
        tracked = rig.g.tracker.total_created
        rig.close()
    return {"walk_bys": walkers, "people_tracked": tracked, "alerts": len(alerts), "alert_kinds": alerts}


def scenario_tamper(n: int) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        rig = Rig(tmp, zones=[])
        lat, recov = [], []
        for _ in range(n):
            t0 = time.monotonic()
            rig.cam.covered = True
            ts = rig.wait_alert("camera_tamper", t0, 6)
            if ts is not None:
                lat.append(ts - t0)
            rig.cam.covered = False
            t1 = time.monotonic()
            while rig.g.tamper.state.tampered and time.monotonic() - t1 < 5:
                time.sleep(0.01)
            recov.append(time.monotonic() - t1)
            time.sleep(1.5)
        rig.close()
    return {"sustain_required_s": 2.0, "time_to_alert_s": summarize(lat, "s", 2),
            "recovery_s": summarize(recov, "s", 2), "detected": f"{len(lat)}/{n}"}


def scenario_drive_safety(n: int) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        rig = Rig(tmp, zones=[])
        d = rig.g.drive
        zero = lambda w: w == (0.0, 0.0)  # noqa: E731

        wd = []
        for i in range(n):
            d.command(0.4 + 0.5 * (i % 2), 0.4 + 0.5 * (i % 2))
            t0 = time.monotonic()
            ts = rig.wait_wheels(zero, 2)
            wd.append((ts - t0) * 1000)
            time.sleep(0.1)

        es = []
        for _ in range(n):
            d.command(0.8, 0.8)
            t0 = time.perf_counter()
            d.emergency_stop()
            assert zero(rig.hw.wheel_outputs())
            es.append((time.perf_counter() - t0) * 1000)
            d.release_estop()
            time.sleep(0.05)

        ob, blocked_ok = [], 0
        for _ in range(max(5, n // 2)):
            rig.hw.set_distance_cm(150)
            time.sleep(0.6)
            stop = False
            import threading

            def hold():
                while not stop:
                    d.command(0.8, 0.8)
                    time.sleep(0.1)
            th = threading.Thread(target=hold, daemon=True)
            th.start()
            time.sleep(0.4)
            t0 = time.monotonic()
            rig.hw.set_distance_cm(15)
            ts = rig.wait_wheels(lambda w: abs(w[0] + w[1]) < 1e-6, 3)
            if ts is not None:
                ob.append((ts - t0) * 1000)
                d.command(-0.6, -0.6)
                l, r = rig.hw.wheel_outputs()
                blocked_ok += int(l < 0 and r < 0)  # reversing away still allowed
            stop = True
            th.join()
        rig.hw.set_distance_cm(150)
        rig.close()
    return {"watchdog_ms_configured": 500, "watchdog_stop": summarize(wd),
            "estop": summarize(es, "ms", 3),
            "obstacle_stop": summarize(ob), "obstacle_reverse_allowed": f"{blocked_ok}/{len(ob)}"}


def scenario_patrol(n: int) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        rig = Rig(tmp, patrol_route=[["forward", 60]])
        alert_lat, stop_after_alert = [], []
        for _ in range(n):
            rig.reset_scene()
            assert rig.g.drive.start_patrol()
            time.sleep(1.0)
            t0 = time.monotonic()
            rig.cam.spawn_person(linger=30, x_view=0.75)
            ts = rig.wait_alert("zone_intrusion", t0, 5)
            if ts is None:
                rig.g.drive.stop_patrol()
                continue
            tz = rig.wait_wheels(lambda w: w == (0.0, 0.0), 3)
            alert_lat.append((ts - t0) * 1000)
            stop_after_alert.append((tz - ts) * 1000)
            rig.g.drive.stop_patrol()
            time.sleep(0.5)
        rig.close()
    return {"time_to_alert": summarize(alert_lat), "wheels_stopped_after_alert": summarize(stop_after_alert)}


def pin_trace() -> list[tuple[float, float, float, str]]:
    """Drive forward, spin, forward again, then the connection 'drops'."""
    import threading

    with tempfile.TemporaryDirectory() as tmp:
        rig = Rig(tmp, zones=[])
        d = rig.g.drive
        rows, stop = [], False
        phase = {"name": "idle"}
        t_start = time.monotonic()

        def sampler():
            while not stop:
                l, r = rig.hw.wheel_outputs()
                rows.append((time.monotonic() - t_start, l, r, phase["name"]))
                time.sleep(0.005)

        th = threading.Thread(target=sampler, daemon=True)
        th.start()
        time.sleep(0.3)
        plan = [("forward", (0.6, 0.6), 1.2), ("spin", (-0.6, 0.6), 0.6), ("forward", (0.75, 0.75), 0.5)]
        last_cmd = 0.0
        for name, (l, r), dur in plan:
            phase["name"] = name
            end = time.monotonic() + dur
            while time.monotonic() < end:
                d.command(l, r)  # 10 Hz, like the dashboard
                last_cmd = time.monotonic() - t_start
                time.sleep(0.1)
        phase["name"] = "connection lost"
        lost_at = last_cmd  # the moment of the last command that arrived
        time.sleep(1.2)
        stop = True
        th.join()
        rig.close()
    return rows, lost_at


def plot_trace(rows, lost_at: float, path: Path) -> float:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.array([r[0] for r in rows])
    left = np.array([r[1] for r in rows])
    right = np.array([r[2] for r in rows])
    after = np.where((t > lost_at) & (np.abs(left) < 1e-9) & (np.abs(right) < 1e-9))[0]
    stop_at = float(t[after[0]]) if len(after) else lost_at

    blue, orange = "#257de0", "#f47230"
    text, muted, grid = "#191919", "#666666", "#e7e7e7"
    fig, ax = plt.subplots(figsize=(9, 3.6), dpi=150)
    fig.patch.set_facecolor("#ffffff")
    ax.axvspan(lost_at, stop_at, color="#fde2d0", lw=0)
    ax.step(t, left, where="post", color=blue, lw=2.5)
    # right drawn dashed on top so both stay visible where the wheels match
    ax.step(t, right, where="post", color=orange, lw=2, dashes=(5, 3))
    ax.axhline(0, color=muted, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(grid)
    ax.grid(axis="y", color=grid, lw=0.8)
    ax.tick_params(colors=muted, labelsize=8)
    ax.set_ylim(-0.75, 0.85)
    ax.set_xlabel("time (s)", color=muted, fontsize=9)
    ax.set_ylabel("H-bridge drive (duty × direction)", color=muted, fontsize=9)
    ax.set_title("Motor outputs read back from simulated GPIO pins", loc="left", color=text, fontsize=11)
    # direct labels instead of relying on colour alone
    j = int(np.searchsorted(t, 1.62))
    ax.annotate("right wheel (forward)", (t[j], right[j]), xytext=(0, 6), textcoords="offset points", color=text, fontsize=8)
    ax.annotate("left wheel (reverse)", (t[j], left[j]), xytext=(0, -12), textcoords="offset points", color=text, fontsize=8)
    ax.annotate(f"last command at {lost_at:.2f} s\n→ watchdog stop after {1000 * (stop_at - lost_at):.0f} ms",
                (stop_at, 0), xytext=(10, 22), textcoords="offset points", color=text, fontsize=8,
                arrowprops={"arrowstyle": "-", "color": muted, "lw": 0.8})
    ax.text(0.33, -0.66, "forward", color=muted, fontsize=8)
    ax.text(1.62, -0.66, "spin left", color=muted, fontsize=8)
    ax.text(2.15, -0.66, "forward", color=muted, fontsize=8)
    ax.legend(handles=ax.lines[0:2], labels=["left wheel", "right wheel"], frameon=False, fontsize=8,
              loc="upper right", labelcolor=text)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return (stop_at - lost_at) * 1000


# ============================================================================ v2
def bench_pose(frames: list[np.ndarray], threads: int) -> dict:
    from guardian_drive.vision import TFLiteDetector
    from guardian_drive.vision.posture import PoseEstimator

    pm = ROOT / "models" / "movenet_single_pose_lightning_ptq.tflite"
    if not pm.is_file():
        return {"skipped": "pose model missing"}
    det = TFLiteDetector(ROOT / "models" / "ssd_mobilenet_v2_coco_quant_postprocess.tflite",
                         ROOT / "models" / "coco_labels.txt", 0.6, threads, ["person"])
    pose = PoseEstimator(pm, threads=threads)
    lat, angles, confident = [], [], 0
    for f in frames[::3][:100]:
        for d in sorted(det.detect(f), key=lambda d: -d.area)[:2]:
            p = pose.estimate(f, d.box)
            lat.append(pose.last_ms)
            if p.confident:
                confident += 1
                angles.append(p.torso_angle)
    return {"pose_latency": summarize(lat), "crops": len(lat), "confident_pct": round(100 * confident / max(1, len(lat)), 1),
            "standing_torso_angle_median_deg": round(st.median(angles), 1) if angles else None,
            "standing_classified_upright_pct": round(100 * sum(a < 55 for a in angles) / max(1, len(angles)), 1)}


def scenario_fall(n: int, down_s: float) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        rig = Rig(tmp, zones=[], care=True, down_seconds=down_s)
        rig.g.set_armed(False)  # care alerts must work even when security is disarmed
        fall_lat, down_lat, missed = [], [], 0
        for _ in range(n):
            rig.reset_scene(2.5)
            rig.cam.spawn_faller(walk_seconds=2.0, x_view=0.35)
            t_collapse = time.monotonic() + 2.0
            tf = rig.wait_alert("fall_detected", t_collapse - 0.5, 6)
            td = rig.wait_alert("person_down", t_collapse - 0.5, down_s + 8)
            if tf is None or td is None:
                missed += 1
                continue
            fall_lat.append((tf - t_collapse) * 1000)
            down_lat.append(td - t_collapse)
        rig.close()
    return {"down_seconds": down_s, "fall_alert_after_collapse": summarize(fall_lat),
            "person_down_after_collapse_s": summarize(down_lat, "s", 2), "detected": f"{n - missed}/{n}"}


def bench_evidence() -> dict:
    from guardian_drive.storage import EventStore

    class T:
        def __init__(self, i):
            self.ts, self.kind, self.score, self.severity = time.time() + i, "zone_intrusion", 60, "high"
            self.message, self.label, self.track_id, self.zone = f"Person {i}", "person", i, "Door"

    img = cv2.imencode(".jpg", np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8))[1]
    frame = cv2.imdecode(img, cv2.IMREAD_COLOR)
    with tempfile.TemporaryDirectory() as tmp:
        st_ = EventStore(Path(tmp), encrypt=True)
        snap_ms = []
        for i in range(100):
            t0 = time.perf_counter()
            name, digest = st_.save_snapshot(frame, time.time() + i)
            st_.add_event(T(i), name, digest)
            snap_ms.append((time.perf_counter() - t0) * 1000)
        for i in range(400):
            st_.audit("127.0.0.1", "arm", {"i": i})
        t0 = time.perf_counter()
        rep_ = st_.chain.verify()
        verify_s = time.perf_counter() - t0
        st_.close()
    return {"encrypt_sign_store_per_alert": summarize(snap_ms), "entries": rep_.entries,
            "files": rep_.files_checked, "verify_seconds": round(verify_s, 2),
            "verify_entries_per_s": round(rep_.entries / verify_s)}


def bench_range() -> dict:
    from guardian_drive.range.scorecard import render_markdown, run_attacks
    import logging as _l
    _l.disable(_l.WARNING)
    res = run_attacks()
    _l.disable(_l.NOTSET)
    return {"markdown": render_markdown(res), "legacy_compromised": sum(r.legacy_compromised for r in res),
            "guardian_compromised": sum(r.guardian_compromised for r in res), "attacks": len(res)}


# ============================================================================ 3. anomaly model
def synthetic_window(rng, hour, kind="normal"):
    h = hour + rng.uniform(0, 1)
    busy = 8 <= hour <= 19
    w = {
        "hour_sin": np.sin(2 * np.pi * h / 24), "hour_cos": np.cos(2 * np.pi * h / 24),
        "weekend": float(rng.random() < 2 / 7),
        "mean_people": rng.uniform(0, 1.5) if busy else 0.0,
        "max_people": float(rng.integers(0, 3)) if busy else 0.0,
        "new_tracks": float(rng.integers(0, 5)) if busy else 0.0,
        "mean_motion": rng.uniform(0.0, 0.05) if busy else rng.uniform(0, 0.003),
        "max_motion": rng.uniform(0.02, 0.1) if busy else rng.uniform(0, 0.006),
        "mean_speed": rng.uniform(0, 0.1) if busy else 0.0,
        "dwell_max": rng.uniform(0, 1) if busy else 0.0,
    }
    if kind == "night_activity":   # someone moving around at night
        w.update(mean_people=rng.uniform(0.6, 1.5), max_people=float(rng.integers(1, 3)),
                 new_tracks=float(rng.integers(1, 4)), mean_motion=rng.uniform(0.02, 0.06),
                 max_motion=rng.uniform(0.06, 0.15), mean_speed=rng.uniform(0.03, 0.1),
                 dwell_max=rng.uniform(0.5, 3))
    elif kind == "crowd":          # unusually many people by day
        w.update(mean_people=rng.uniform(4, 7), max_people=float(rng.integers(6, 10)),
                 new_tracks=float(rng.integers(10, 20)), mean_motion=rng.uniform(0.1, 0.2),
                 max_motion=rng.uniform(0.2, 0.35))
    elif kind == "long_dwell":     # one person lingering many minutes by day
        w.update(mean_people=1.0, max_people=1.0, new_tracks=1.0, mean_speed=rng.uniform(0, 0.01),
                 dwell_max=rng.uniform(6, 10))
    return w


def bench_anomaly(seed: int = 0) -> dict:
    from guardian_drive.security import AnomalyModel

    rng = np.random.default_rng(seed)
    with tempfile.TemporaryDirectory() as tmp:
        m = AnomalyModel(Path(tmp), min_samples=100, contamination=0.03)
        for _ in range(14):
            for h in range(24):
                m.add_sample(synthetic_window(rng, h))
        m.train()
        res = {"train_windows": 14 * 24}
        normal = [m.score(synthetic_window(rng, h))[1] for _ in range(3) for h in range(24)]
        fp = sum(normal)
        res["normal_test_windows"] = len(normal)
        res["false_positive_rate_pct"] = round(100 * fp / len(normal), 1)
        tp_total, n_total = 0, 0
        for kind, hours in [("night_activity", [0, 1, 2, 3, 4, 23]), ("crowd", list(range(9, 18))),
                            ("long_dwell", list(range(9, 18)))]:
            flags = [m.score(synthetic_window(rng, int(rng.choice(hours)), kind))[1] for _ in range(20)]
            res[f"recall_{kind}_pct"] = round(100 * sum(flags) / len(flags), 1)
            tp_total += sum(flags)
            n_total += len(flags)
        res["recall_overall_pct"] = round(100 * tp_total / n_total, 1)
        res["precision_pct"] = round(100 * tp_total / max(1, tp_total + fp), 1)
    return res


# ============================================================================ report
def run_tests() -> str:
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:warnings"], cwd=ROOT,
                       capture_output=True, text=True)
    return r.stdout.strip().splitlines()[-1] if r.stdout else "tests not run"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--report-only", action="store_true", help="rebuild RESULTS.md from results.json")
    args = ap.parse_args()
    if args.report_only:
        write_markdown(json.loads((OUT / "results.json").read_text()))
        return
    reps = 3 if args.quick else 1
    import os
    threads = args.threads or min(4, os.cpu_count() or 2)
    OUT.mkdir(parents=True, exist_ok=True)

    env = {
        "date": time.strftime("%Y-%m-%d"),
        "cpu": next((l.split(":", 1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines()
                     if l.startswith("model name")), platform.processor()) if Path("/proc/cpuinfo").exists()
        else platform.processor(),
        "cores": os.cpu_count(), "python": platform.python_version(), "os": platform.platform(terse=True),
        "tflite_threads": threads,
        "versions": {p: version(p) for p in ("ai-edge-litert", "opencv-python-headless", "scikit-learn",
                                            "numpy", "gpiozero", "fastapi")
                     if _installed(p)},
    }
    results = {"environment": env}
    log("AI on real video ...")
    frames = video_frames(get_video(), 300)
    results["ai"] = bench_ai(frames, threads)
    results["pipeline"] = bench_pipeline(frames, threads)
    log("HIL: zone intrusion ...")
    results["zone"] = scenario_zone(10 // reps)
    log("HIL: loitering ...")
    results["loiter"] = scenario_loiter(max(2, 5 // reps), 8.0)
    log("HIL: false alarms ...")
    results["false_alarms"] = scenario_false_alarms(6 // reps if reps > 1 else 6)
    log("HIL: tamper ...")
    results["tamper"] = scenario_tamper(8 // reps)
    log("HIL: drive safety ...")
    results["drive"] = scenario_drive_safety(20 // reps)
    log("HIL: patrol ...")
    results["patrol"] = scenario_patrol(max(2, 5 // reps))
    log("HIL: pin trace ...")
    rows, lost_at = pin_trace()
    with open(OUT / "pin_trace.csv", "w") as fh:
        fh.write("t_s,left,right,phase\n")
        fh.writelines(f"{t:.4f},{l:.3f},{r:.3f},{p}\n" for t, l, r, p in rows)
    results["pin_trace_watchdog_ms"] = round(plot_trace(rows, lost_at, DOCS / "images" / "pin_trace.png"), 1)
    log("v2: pose model ...")
    results["pose"] = bench_pose(frames, threads)
    log("v2: fall scenarios ...")
    results["fall"] = scenario_fall(max(2, 5 // reps), 5.0)
    log("v2: evidence chain ...")
    results["evidence"] = bench_evidence()
    log("v2: attack lab ...")
    results["range"] = bench_range()
    (DOCS / "RANGE_RESULTS.md").write_text("# Attack lab scorecard\n\nGenerated by `guardian-drive range`.\n\n"
                                         + results["range"]["markdown"] + "\n", encoding="utf-8")
    log("anomaly model ...")
    results["anomaly"] = bench_anomaly()
    log("test suite ...")
    results["tests"] = run_tests()
    (OUT / "results.json").write_text(json.dumps(results, indent=2))
    write_markdown(results)
    log(f"done -> {DOCS / 'RESULTS.md'}")


def _installed(pkg: str) -> bool:
    try:
        version(pkg)
        return True
    except Exception:
        return False


def write_markdown(r: dict) -> None:
    e, ai, pl = r["environment"], r["ai"], r["pipeline"]
    z, lo, fa, ta, dr, pa, an = r["zone"], r["loiter"], r["false_alarms"], r["tamper"], r["drive"], r["patrol"], r["anomaly"]
    dl = ai["detector_latency"]
    md = f"""# Results

> **These are simulation results, not measurements from a physical robot.**
> The AI numbers come from the real model running on real video on a desktop-class CPU.
> The drive and alert numbers come from a **hardware-in-the-loop (HIL) simulation**: the full Guardian
> stack runs in real time with the *same* Raspberry Pi GPIO driver code (gpiozero `Motor`,
> `DistanceSensor`), but on gpiozero's simulated pins and an emulated HC-SR04, with a synthetic camera scene.
> Raspberry Pi timings will differ - see [What changes on a real Pi](#what-changes-on-a-real-pi).
> Reproduce everything with `python benchmarks/run_results.py`.

**Test environment:** {e['cpu']}, {e['cores']} cores, Python {e['python']}, {e['date']}.
TFLite threads: {e['tflite_threads']}. Test suite: **{r['tests']}**.

## Summary

| Capability | Result |
|---|---|
| AI detection latency (SSD-MobileNet v2 int8, 300x300) | **{dl['mean']} ms** mean, {dl['p95']} ms p95 |
| Full pipeline cost per frame (detect every {pl['every_n_frames']}nd frame + track + score + overlay + JPEG) | **{pl['pipeline_ms_per_frame']['mean']} ms** → ~{pl['max_fps']:.0f} fps of processing headroom (camera runs at 20 fps) |
| Tracker ID switches reduced by confidence hysteresis | **{ai['track_id_reduction_pct']}%** fewer IDs ({ai['track_ids']['baseline']} → {ai['track_ids']['hysteresis']}) |
| Zone intrusion → alert | **{z['time_to_alert']['median']:.0f} ms** median, {z['time_to_alert']['p95']:.0f} ms p95 ({z['detected']} detected) |
| Loitering ({lo['loiter_seconds']:.0f} s threshold) → alert | {lo['time_to_alert_s']['median']} s median ({lo['detected']} detected) |
| Camera covered → tamper alert | {ta['time_to_alert_s']['median']} s median (2 s confirmation window by design; {ta['detected']}) |
| False alerts from {fa['walk_bys']} daytime walk-bys outside any zone | **{fa['alerts']}** |
| Connection lost → motors stopped (500 ms watchdog) | **{dr['watchdog_stop']['median']:.0f} ms** median, {dr['watchdog_stop']['max']:.0f} ms max |
| Obstacle at 15 cm → forward motion blocked | {dr['obstacle_stop']['median']:.0f} ms median; reversing away still allowed {dr['obstacle_reverse_allowed']} |
| Emergency stop → pins at zero | {dr['estop']['median']} ms |
| Patrol: intruder alert → robot holds position | {pa['wheels_stopped_after_alert']['median']:.0f} ms after the alert |
| ML anomaly model (synthetic data) | recall **{an['recall_overall_pct']}%**, false-positive rate **{an['false_positive_rate_pct']}%** |

## 1. AI on real video

Input: OpenCV's public pedestrian sample (`vtest.avi`, 768x576, resized to 640x480), first 300 frames, on average
{ai['persons_per_frame_mean']} people per frame at confidence >= 0.5.

| Metric | mean | median | p95 | max |
|---|---|---|---|---|
| Detector latency (ms, incl. resize + colour conversion) | {dl['mean']} | {dl['median']} | {dl['p95']} | {dl['max']} |
| Full pipeline per frame (ms) | {pl['pipeline_ms_per_frame']['mean']} | {pl['pipeline_ms_per_frame']['median']} | {pl['pipeline_ms_per_frame']['p95']} | {pl['pipeline_ms_per_frame']['max']} |

**Tracker stability.** The same detector, the same frames: a plain IoU tracker created
{ai['track_ids']['baseline']} track IDs; with confidence hysteresis (weak detections may continue a
track but never start one) it created {ai['track_ids']['hysteresis']} - **{ai['track_id_reduction_pct']}% fewer identity switches**,
which keeps dwell-time and loitering measurements from resetting when a person's confidence dips.

## 2. Hardware-in-the-loop scenarios

![Motor outputs read back from simulated GPIO pins](images/pin_trace.png)

*The dashboard sends drive commands at 10 Hz. When they stop ("connection lost"), the watchdog
de-energises both H-bridge channels {r['pin_trace_watchdog_ms']:.0f} ms later. Raw samples:
`benchmarks/results/pin_trace.csv`.*

| Scenario | n | median | p95 / max | Notes |
|---|---|---|---|---|
| Intruder appears inside a restricted zone → `zone_intrusion` alert | {z['time_to_alert']['n']} | {z['time_to_alert']['median']:.0f} ms | {z['time_to_alert']['p95']:.0f} ms | includes 2-hit track confirmation |
| Person stands still → `loitering` alert (threshold {lo['loiter_seconds']:.0f} s) | {lo['time_to_alert_s']['n']} | {lo['time_to_alert_s']['median']} s | {lo['time_to_alert_s']['max']} s | ≈ threshold + confirmation |
| Lens covered → `camera_tamper` alert | {ta['time_to_alert_s']['n']} | {ta['time_to_alert_s']['median']} s | {ta['time_to_alert_s']['max']} s | 2 s sustain avoids alerts on brief shadows |
| Lens uncovered → tamper state clears | {ta['recovery_s']['n']} | {ta['recovery_s']['median']} s | {ta['recovery_s']['max']} s | |
| Drive commands stop → both wheels at 0 (watchdog 500 ms) | {dr['watchdog_stop']['n']} | {dr['watchdog_stop']['median']:.0f} ms | {dr['watchdog_stop']['max']:.0f} ms | 20 ms watchdog tick |
| Obstacle placed at 15 cm while driving forward → forward blocked | {dr['obstacle_stop']['n']} | {dr['obstacle_stop']['median']:.0f} ms | {dr['obstacle_stop']['max']:.0f} ms | emulated HC-SR04, median-of-5 filter |
| E-stop pressed → pins at zero | {dr['estop']['n']} | {dr['estop']['median']} ms | {dr['estop']['max']} ms | synchronous |
| Patrolling, intruder enters zone → alert | {pa['time_to_alert']['n']} | {pa['time_to_alert']['median']:.0f} ms | {pa['time_to_alert']['max']:.0f} ms | |
| ... → robot stops to watch | {pa['wheels_stopped_after_alert']['n']} | {pa['wheels_stopped_after_alert']['median']:.0f} ms | {pa['wheels_stopped_after_alert']['max']:.0f} ms | after the alert |
| {fa['walk_bys']} people walk past (daytime, no zones) | - | **{fa['alerts']} alerts** | - | {fa['people_tracked']} tracks created; person alone scores 30 < 60 threshold |

In these scenarios the detection stage is the simulator's ground truth (the synthetic people are not
photographic), so the timings measure tracking, rules, alerting and motor control. Detector cost is
measured separately in section 1; add one detector call (~{dl['mean']:.0f} ms here) for the full picture.

### Bugs the HIL simulation caught

These passed the plain simulator and the unit tests, and only surfaced once the real gpiozero driver code
ran against simulated pins:

1. **Watchdog latency doubled by a blocking sensor read.** The distance sensor was polled inside the watchdog
   loop; gpiozero's `DistanceSensor` read blocks while it fills its sample queue. Stop latency with a 300 ms watchdog
   measured **~666 ms**. Fix: separate sensor thread, 20 ms watchdog tick → now within {dr['watchdog_stop']['max'] - 500:.0f} ms of the setting.
2. **"No echo yet" read as an obstacle touching the bumper.** At start-up the sensor reports 0 cm, which blocked
   forward driving. Fix: readings below the HC-SR04's 2 cm minimum are treated as "no reading".
3. **Documentation error.** gpiozero 2.x puts PWM on the direction pins and holds ENA/ENB high, not the other way round.
   Wiring docs corrected.

## 3. ML anomaly model

Synthetic activity data (not real recordings): 14 days of one-minute windows sampled hourly ({an['train_windows']} windows) with
busy days (0-3 people, moderate motion) and still nights. Test set: 3 new normal days ({an['normal_test_windows']} windows) plus
20 windows each of three anomaly types.

| Anomaly type | Recall |
|---|---|
| Activity at night (00:00-05:00, 23:00) | {an['recall_night_activity_pct']}% |
| Crowd by day (6-10 people) | {an['recall_crowd_pct']}% |
| One person lingering 6-10 min by day | {an['recall_long_dwell_pct']}% |
| **Overall** | **{an['recall_overall_pct']}%** |
| False-positive rate on normal windows | {an['false_positive_rate_pct']}% |
| Precision | {an['precision_pct']}% |

The model reliably catches crowds and most night-time activity, but **misses most long-dwell cases (only {an['recall_long_dwell_pct']}% caught)**.
One person standing still by day looks statistically close to normal daytime activity. That is why Guardian Drive pairs
the ML model with explicit rules: the `loitering` rule catches every one of those cases (section 2). The ML model is a
backstop for patterns nobody wrote a rule for, not a replacement for rules.

Real-world accuracy depends on how varied a camera's "normal" is and must be measured after deployment (the model
learns on-device).

## What changes on a real Pi

- **AI speed:** expect several times slower than this desktop CPU on a Pi 4, and faster on a Pi 5. Run
  `guardian-drive selftest` on the Pi for the real number and raise `detector.every_n_frames` if needed.
  Alert latency grows by roughly one detector call.
- **Watchdog / e-stop:** the logic is identical; gpiozero on a Pi drives the pins through lgpio, so expect a
  few extra milliseconds per pin write.
- **Ultrasonic:** real echoes are noisier than the emulation (soft surfaces, angles); the median filter helps,
  but test the obstacle stop with the wheels off the ground first.
- **Camera:** real lighting, motion blur and lens quality affect both detection and tamper thresholds.

Replace this page with measurements from the robot once it is built: the same script runs on the Pi.
"""
    if "fall" in r:
        md = add_v2(md, r)
    md = add_v3v4(md)
    (DOCS / "RESULTS.md").write_text(md, encoding="utf-8")


def add_v2(md: str, r: dict) -> str:
    po, fa, ev, rg = r.get("pose", {}), r["fall"], r["evidence"], r["range"]
    rows = (f"| **v2** Fall → `fall_detected` alert (care mode, disarmed) | **{fa['fall_alert_after_collapse']['median']:.0f} ms**"
            f" after the collapse ({fa['detected']}) |\n"
            f"| **v2** Person stays down → `person_down` alert ({fa['down_seconds']:.0f} s setting) | "
            f"{fa['person_down_after_collapse_s']['median']} s after the collapse |\n")
    if "pose_latency" in po:
        rows += (f"| **v2** MoveNet pose per person (standing people classified upright) | "
                 f"{po['pose_latency']['mean']} ms ({po['standing_classified_upright_pct']}%) |\n")
    rows += (f"| **v2** Encrypt + sign + store one alert snapshot | {ev['encrypt_sign_store_per_alert']['median']} ms |\n"
             f"| **v2** Verify evidence chain ({ev['entries']} entries, {ev['files']} files) | {ev['verify_seconds']} s |\n"
             f"| **v2** Attack lab: same 7 attacks on both designs | original **{rg['legacy_compromised']}/{rg['attacks']}"
             f" compromised**, Guardian Drive **{rg['guardian_compromised']}/{rg['attacks']}** |\n")
    md = md.replace("\n## 1. AI on real video", rows + "\n## 1. AI on real video", 1)
    pose_txt = ""
    if "pose_latency" in po:
        pose_txt = (f"MoveNet Lightning ran on {po['crops']} person crops from the pedestrian video: "
                    f"{po['pose_latency']['mean']} ms mean per person; the shoulders and hips were confident in "
                    f"{po['confident_pct']}% of crops, and {po['standing_classified_upright_pct']}% of those "
                    f"(all of them standing or walking) were classified upright (median torso angle "
                    f"{po['standing_torso_angle_median_deg']}° from vertical; 'lying' starts at 55°). When the pose is not "
                    "confident, the box-shape fallback decides.\n\n")
    section = f"""
## 4. v2: care mode, evidence integrity and the attack lab

### Fall and person-down detection

{pose_txt}| Scenario (HIL, security **disarmed**) | n | median | max |
|---|---|---|---|
| Person collapses → `fall_detected` alert | {fa['fall_alert_after_collapse']['n']} | {fa['fall_alert_after_collapse']['median']:.0f} ms | {fa['fall_alert_after_collapse']['max']:.0f} ms |
| Person stays down → `person_down` alert (setting: {fa['down_seconds']:.0f} s) | {fa['person_down_after_collapse_s']['n']} | {fa['person_down_after_collapse_s']['median']} s | {fa['person_down_after_collapse_s']['max']} s |

The synthetic people are drawings, so the HIL scenarios use the box-shape signal; the pose model is measured on
real video above. Real falls by real people are evaluated on the public GMDCSA-24 dataset in
[section 5](#5-v3-real-falls-sound-events-and-autonomy).

### Evidence integrity

| Metric | Result |
|---|---|
| Encrypt (AES-256-GCM) + hash + sign (Ed25519) + store one 640x480 snapshot | {ev['encrypt_sign_store_per_alert']['median']} ms median |
| Verify {ev['entries']} chained entries and decrypt + hash {ev['files']} files | {ev['verify_seconds']} s ({ev['verify_entries_per_s']} entries/s) |

Tamper tests (all in `tests/test_v2.py`): editing an entry, deleting one, swapping a snapshot file and
re-computing a hash without the signing key are each detected and pinpointed to the first bad entry; an
exported bundle verifies with the standalone script on another machine.

### Attack lab

{rg['markdown']}

Reproduce with `guardian-drive range` (everything runs on 127.0.0.1).
"""
    return md.replace("\n## What changes on a real Pi", section + "\n## What changes on a real Pi", 1)


def _load(name: str) -> dict | None:
    p = OUT / name
    return json.loads(p.read_text()) if p.is_file() else None


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def add_v3v4(md: str) -> str:
    """Sections 5-6 from the dataset and simulation benchmarks (each has its own script)."""
    fd, fm, se = _load("fall_dataset.json"), _load("fall_model.json"), _load("sound_events.json")
    nv, pf, fe, rb = _load("navigation.json"), _load("puf.json"), _load("federated.json"), _load("robustness.json")
    rows, sec = "", ""
    if fd and fm:
        cv = fm["cross_validated"]
        rows += (f"| **v3** Real falls (GMDCSA-24, 160 clips, unseen subjects) | sensitivity **{_pct(cv['sensitivity'])}**, "
                 f"specificity {_pct(cv['specificity'])}, F1 {cv['f1']} (v2 rules: {_pct(fd['default_all']['sensitivity'])}"
                 f" sensitivity) |\n")
    if se:
        g = se["glass"]
        rows += (f"| **v3** Glass break (ESC-50, 2000 clips) | AUC {g['auc']}, recall {_pct(g['recall'])} at "
                 f"{g['false_alarm_rate_pct']}% false alarms; smoke/CO pattern detector: "
                 f"{se['alarm_pattern']['fired_on']} false alarms |\n")
    if nv:
        ms = [m for k, m in nv["missions"].items() if k.startswith("goto")]
        ok = sum(m["result"].startswith("arrived") for m in ms)
        rows += (f"| **v3** Autonomous navigation (sim) | {ok}/{len(ms)} missions, localisation error "
                 f"{max(m['loc_err_mean_m'] for m in ms) * 100:.1f} cm mean (odometry drift up to "
                 f"{max(m['odom_err_end_m'] for m in nv['missions'].values()) * 100:.0f} cm); self-docked: "
                 f"{'yes' if nv['missions']['dock'].get('docked') else 'no'} |\n")
    if pf:
        rows += (f"| **v4** PUF identity (emulated SRAM, {pf['chips']} chips) | key failures -20..85 °C: "
                 f"**{max(pf['key_failure_rate'].values()):.0%}**, inter-chip distance {pf['inter_distance_pct']['mean']}%, "
                 f"clones recovered key {pf['clone_key_recoveries']} |\n")
    if fe:
        r = fe["results_by_local_days"]
        rows += (f"| **v4** Federated baseline, new home after 6 h | AUC **{r['fed_local']['0.25']['auc']}** vs "
                 f"{r['local_iforest']['0.25']['auc']} local-only (synthetic homes); with DP ε=1: "
                 f"{r['fed_local_dp1']['0.25']['auc']} |\n")
    if rb:
        a = rb["adversarial_patch"]
        rows += (f"| **v4** Detector robustness | recall under heavy motion blur "
                 f"{_pct(rb['corruptions']['motion_blur'][2]['recall'])}, very low light "
                 f"{_pct(rb['corruptions']['low_light'][2]['recall'])}; black-box patch attack "
                 f"{_pct(a['success_rate'])} success |\n")
    md = md.replace("\n## 1. AI on real video", rows + "\n## 1. AI on real video", 1)

    if fd and fm:
        cv, fi = fm["cross_validated"], fm["feature_importance"]
        top = ", ".join(f"`{k}` {v:.2f}" for k, v in list(fi.items())[:3])
        folds = " / ".join(f"{_pct(f['test']['sensitivity'])} sens., {_pct(f['test']['specificity'])} spec."
                           for f in fm["folds"])
        sec += f"""
## 5. v3: real falls, sound events and autonomy

### Fall detection on real people (GMDCSA-24)

Dataset: **GMDCSA-24** (Alam, Sufian, Dutta, Leo and Hameed, *Data in Brief* 57, 2024,
[doi:10.1016/j.dib.2024.110892](https://doi.org/10.1016/j.dib.2024.110892)): {fd['clips']} short clips of
4 actors in 3 real homes, recorded on a 720p laptop webcam. Using the release's folder labels: {fd['falls']} falls
and {fd['adl']} activities of daily living, including the hard ones (lying down to sleep, push-ups, picking
things up). The paper's abstract counts 81 / 79; the clip-level labels used here come from the repository.
No frames are redistributed; only aggregate numbers are published.

The full on-robot pipeline was replayed on every clip (SSD-MobileNet person detection, tracking, MoveNet pose,
the fall logic): {fd['frames_analysed']:,} frames, a person was detected in {fd['frames_with_person_pct']}% and the
pose was confident in {fd['pose_confident_pct']}% of those.

| Detector | Evaluated on | Sensitivity | Specificity | Precision | F1 |
|---|---|---|---|---|---|
| v2 rules, default settings | all 160 clips | {_pct(fd['default_all']['sensitivity'])} | {_pct(fd['default_all']['specificity'])} | {_pct(fd['default_all']['precision'])} | {fd['default_all']['f1']} |
| v2 rules, tuned on subjects 1-2 | subjects 3-4 (unseen) | {_pct(fd['tuned_test']['sensitivity'])} | {_pct(fd['tuned_test']['specificity'])} | {_pct(fd['tuned_test']['precision'])} | {fd['tuned_test']['f1']} |
| **v3 learned model** (gradient boosting on 2 s windows) | unseen subjects, both folds pooled | **{_pct(cv['sensitivity'])}** | **{_pct(cv['specificity'])}** | {_pct(cv['precision'])} | **{cv['f1']}** |

The rule-based v2 detector was too conservative on real video: it missed two out of three falls (slow,
partial or sideways falls rarely produce the sharp box/pose change the rules wait for). v3 replaces it with a
small gradient-boosted model over 12 motion and shape features of the person's track in a 2 s window
(most important: {top}), exported as plain JSON ({fm['model_bytes'] // 1000} KB, no pickle) and evaluated
**leave-subjects-out**: train on two actors, test on the other two, then swap (folds: {folds}).
Median alert latency {cv['latency_median_s']} s after the fall starts. Threshold {fm['final_threshold']}.

Most remaining false alarms were people deliberately lying down on a bed or sofa, which is why v3 adds
**rest zones**: draw the bed/sofa and "person down" is not raised there (a fall *onto* the floor next to it still is).
The live tracker also re-identifies a person whose track splits mid-fall and escalates if someone fell and then
vanished from view (e.g. behind furniture), instead of silently dropping them.

Caveats: 4 actors, staged falls, one camera type. Elderly real-world falls are slower and often partial; collect
consented data in the target home before relying on it. Care mode is an assistive alert, not a medical device.
"""
    if se:
        g, ex = se["glass"], se.get("glass_experiment_3_windows", {})
        fa = ", ".join(f"{k.replace('_', ' ')} ({n})" for k, n in g["false_alarm_categories"][:3])
        sec += f"""
### Sound events (ESC-50)

Dataset: **ESC-50** (K. J. Piczak, *ESC: Dataset for Environmental Sound Classification*, ACM Multimedia 2015):
2,000 five-second clips in 50 classes, official 5 folds. The robot listens for:

| Event | Method | Result on ESC-50 |
|---|---|---|
| Smoke alarm (T3) / CO alarm (T4) | tone tracking (3-4 kHz) + the standard temporal beep pattern | **{se['alarm_pattern']['fired_on']} false alarms in {se['alarm_pattern']['clips']} clips** (incl. clock alarms, sirens, birds); detects synthetic T3/T4 patterns in tests |
| Glass breaking | log-mel features + gradient boosting, threshold chosen inside each training fold | AUC **{g['auc']}**, recall {_pct(g['recall'])}, precision {_pct(g['precision'])}, false alarms {g['false_alarm_rate_pct']}% of other clips |
| Loud noise | level jump above the adaptive background | - |

Glass break is genuinely hard with {g['glass_clips']} positive clips: most false alarms are {fa}. A
3-window variant raised precision ({_pct(ex.get('precision', 0))}) but lost recall ({_pct(ex.get('recall', 0))}), so the
1-window model ships. Treat glass break as a hint that sends the robot to look, not as a confirmed break-in.
ESC-50 contains no smoke/CO alarms, so the alarm detector's *sensitivity* is only tested on synthetic patterns.
"""
    if nv:
        ms = nv["missions"]
        tab = "\n".join(f"| {k.replace('_', ' ')} | {m['result']} | {m['time_s']} s | {m['loc_err_mean_m'] * 100:.1f} cm |"
                         f" {m['loc_err_max_m'] * 100:.1f} cm | {m['odom_err_end_m'] * 100:.0f} cm |" for k, m in ms.items())
        sec += f"""
### Autonomous navigation (simulation)

The real `Navigator` (occupancy grid, A* on an inflated map, pure pursuit, lidar scan-matching (ICP) against the
map, AprilTag visual docking) drove a simulated robot through an 8 x 6 m flat in real time, with noisy wheel
odometry and a simulated 180-beam lidar. Reproduce with `python benchmarks/navigation_sim.py`.

| Mission | Result | Time | Localisation error (mean) | (max) | Raw odometry error at end |
|---|---|---|---|---|---|
{tab}

Scan matching keeps the position estimate within a few centimetres while wheel odometry alone drifts by tens of
centimetres; {nv['localization']['corrections']} corrections were accepted and {nv['localization']['rejected']}
rejected by the gating rule. In the last mission a box was dropped in front of the robot mid-route: the live lidar
marked it, the planner routed round it, and the physics recorded zero collisions. Battery-driven auto-docking and
resuming an interrupted patrol are covered by the tests.

A real robot adds wheel slip, lidar reflections from glass and mirrors, and doors that move; build the map
on the robot itself and keep the cliff sensors and watchdog as the safety layer underneath.
"""
    if pf or fe or rb:
        sec += "\n## 6. v4: hardware identity, federated learning and robustness\n"
    if pf:
        intra = ", ".join(f"{t} °C {v}%" for t, v in pf["intra_distance_pct"].items())
        sec += f"""
### PUF device identity

An emulated SRAM PUF ({pf['chips']} chips x {pf['cells']} cells, mismatch + temperature-dependent noise + ageing
drift) feeds a fuzzy extractor (dark-bit masking + code-offset with a {pf['repetition']}x repetition code) that
re-derives a {pf['key_bits']}-bit key at every boot; only public helper data is stored. The key seeds the robot's
Ed25519 identity for challenge-response attestation (`/api/attest`, `guardian-drive puf verify`).
Reproduce with `python benchmarks/puf_eval.py`.

| Metric | Result | Ideal |
|---|---|---|
| Intra-chip distance (reliability) | {intra} | low (SRAM PUFs: ~3-10%) |
| Inter-chip distance (uniqueness) | {pf['inter_distance_pct']['mean']}% (min {pf['inter_distance_pct']['min']}%, max {pf['inter_distance_pct']['max']}%) | 50% |
| Bit aliasing | {pf['bit_aliasing_pct']['mean']}% ± {pf['bit_aliasing_pct']['std']}% | 50% |
| Key reconstruction failures, -20 to 85 °C | {max(pf['key_failure_rate'].values()):.0%} | 0 |
| ... after 5 years of simulated ageing | {pf['aged_5y_failures']} | 0 |
| Another chip given the stolen helper data | {pf['clone_key_recoveries']} keys recovered | 0 |

This is an emulation: a Raspberry Pi does not expose its SRAM power-up state, so on hardware the bits come from
an external SRAM or a microcontroller that dumps its uninitialised RAM (`SramDumpPuf`). The ageing result shows
why real deployments re-enrol or use a stronger code (BCH) for long lifetimes.
"""
    if fe:
        r = fe["results_by_local_days"]
        names = {"local_iforest": "Local Isolation Forest (v1/v2 model)", "local_gaussian": "Local Gaussian baseline",
                 "fed_local": "**Federated prior + local**", "fed_local_dp1": "Federated + local, DP ε = 1",
                 "fed_local_dp05": "Federated + local, DP ε = 0.5"}
        days = ["0.25", "1", "3", "7"]
        tab = "\n".join(f"| {names[k]} | " + " | ".join(f"{r[k][d]['auc']} / {r[k][d]['tpr_at_1pct_fpr']}" for d in days)
                         + " |" for k in names)
        sec += f"""
### Federated anomaly learning

Each home keeps per-time-of-day sufficient statistics (count, sum, sum of outer products) of clipped activity
features. Homes add Gaussian noise (differential privacy) and pairwise masks that cancel only in the sum (secure
aggregation; max relative error after unmasking {fe['secure_aggregation_max_rel_error']:.0e}); the server learns
only the total. A new home starts from that federated prior and shrinks towards its own data.

Evaluated on {fe['setup']['test_homes']} new homes ({fe['setup']['anomalies_per_test_home']} injected intrusions and
loitering windows each, 7 test days) after a federation of {fe['setup']['train_homes']} homes. Cells are
**AUC / detection rate at 1% false positives**. Reproduce with `python benchmarks/federated_sim.py`.

| Model | 6 h of local data | 1 day | 3 days | 7 days |
|---|---|---|---|---|
{tab}

The federated prior removes the cold start: useful detection from the first hours instead of after days. DP costs
accuracy early (ε = 0.5 is expensive) and matters less as local data grows. The local Gaussian dips on days 1-3
because it has not yet seen a weekend. **The homes are synthetic** (4 household routines with jitter); real
households are messier, so treat the size of the gap as indicative.
"""
    if rb:
        c = rb["corruptions"]

        def cell(k, i):
            row = c[k][i]
            t = _pct(row["recall"])
            return t + (f" ({_pct(row['with_clahe']['recall'])} with CLAHE)" if "with_clahe" in row else "")
        tab = "\n".join(f"| {k.replace('_', ' ')} | " + " | ".join(cell(k, i) for i in range(3)) + " |" for k in c)
        a = rb["adversarial_patch"]
        sec += f"""
### Detector robustness and an adversarial patch

{rb['setup']['frames']} frames of the pedestrian video, {rb['setup']['pseudo_label_people']} people. Labels are the
detector's own confident boxes on the clean frame, so this measures **degradation relative to clean**.
Reproduce with `python benchmarks/robustness.py`.

| Corruption | Mild | Medium | Severe |
|---|---|---|---|
{tab}

- **Darkness and motion blur are the real enemies.** Below about 10% of normal light, or with a 25-pixel blur,
  the detector sees almost nobody. Software contrast enhancement (CLAHE) recovers fog but not darkness, so the
  answer is hardware: a NoIR camera with IR illuminators, a faster shutter, and the tamper detector flagging a
  dark or blurred view (already in place).
- **Black-box adversarial patch:** a random-search attack using only the detector's output scores hid
  {_pct(a['success_rate'])} of people within {a['query_budget']} queries (median {a['median_queries_when_successful']}
  queries when it worked) with a patch of ~{a['mean_patch_px']:.0f} px on the torso; a random patch of the
  same size hid {_pct(a['random_patch_success_rate'])}. This is a digital attack with unlimited query access, an
  upper bound on a real attacker, but it is a reason not to rely on the person detector alone: sound events,
  the activity-anomaly model (fed by raw scene motion) and a second viewpoint (v4 camera link) do not depend on it.
"""
    return md.replace("\n## What changes on a real Pi", sec + "\n## What changes on a real Pi", 1)


if __name__ == "__main__":
    main()
