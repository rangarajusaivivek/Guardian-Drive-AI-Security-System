"""The Guardian: real-time pipeline that ties everything together.

    camera --> motion/tamper --> AI detector (every Nth frame) --> tracker
           --> threat engine (+ anomaly model) --> events / alerts / patrol pause
           --> annotated frame --> MJPEG stream + WebSocket telemetry
"""
from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from collections import deque

import cv2
import numpy as np

from .alerts import Notifier
from .config import Config, use_real_hardware
from .drive import DriveController
from .hardware import SimDistance, SyntheticCamera, open_camera, open_distance, open_motors
from .security import AnomalyModel, ThreatEngine, parse_zones
from .security.threats import severity
from .storage import EventStore
from .evidence import pack_clip
from .vision import MotionDetector, TamperDetector, Tracker, build_detector
from .vision.posture import build_fall_detector

log = logging.getLogger(__name__)

SEVERITY_COLORS = {"critical": (40, 40, 230), "high": (30, 110, 245), "medium": (30, 200, 240),
                   "low": (120, 200, 120)}


class EventBus:
    """Thread-safe fan-out from the pipeline thread to asyncio WebSocket clients."""

    def __init__(self) -> None:
        self._subs: set[tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = set()
        self._lock = threading.Lock()

    def subscribe(self, loop: asyncio.AbstractEventLoop, maxsize: int = 100):
        q: asyncio.Queue = asyncio.Queue(maxsize=maxsize)
        with self._lock:
            self._subs.add((loop, q))
        return q

    def unsubscribe(self, q) -> None:
        with self._lock:
            self._subs = {s for s in self._subs if s[1] is not q}

    @staticmethod
    def _put(q: asyncio.Queue, msg) -> None:
        if q.full():
            try:
                q.get_nowait()  # drop oldest for slow clients
            except asyncio.QueueEmpty:
                pass
        q.put_nowait(msg)

    def publish(self, msg: dict) -> None:
        with self._lock:
            subs = list(self._subs)
        for loop, q in subs:
            try:
                loop.call_soon_threadsafe(self._put, q, msg)
            except RuntimeError:
                self.unsubscribe(q)  # loop closed

    @property
    def subscribers(self) -> int:
        return len(self._subs)


class Guardian:
    def __init__(self, cfg: Config, secrets: dict | None = None, *, camera=None, motors=None,
                 distance=None, real_hardware: bool | None = None, hil=None) -> None:
        self.cfg = cfg
        self.hil = hil  # MockHardware when running hardware-in-the-loop simulation
        self.real_hardware = use_real_hardware(cfg) if real_hardware is None else real_hardware
        data = cfg.data_path
        self.state_path = data / "state.json"
        state = self._load_state()

        self.motors = motors or open_motors(cfg, self.real_hardware)
        self.distance = distance or open_distance(cfg, self.real_hardware)
        self.drive = DriveController(self.motors, self.distance, cfg.drive)
        heading = getattr(self.motors, "pose", None)
        self.camera = camera or open_camera(cfg, self.real_hardware,
                                            heading_provider=(lambda: heading()[0]) if heading else None)
        self.detector = build_detector(cfg, self.camera)
        self.motion = self.detector if isinstance(self.detector, MotionDetector) else MotionDetector()
        self.tracker = Tracker(new_track_confidence=cfg.detector.min_confidence
                               if self.detector.name == "tflite" else 0.0)
        self.tamper = TamperDetector()
        zones_raw = state.get("zones") if state.get("zones") is not None else cfg.threats.zones
        try:
            zones = parse_zones(zones_raw)
        except ValueError as exc:
            log.error("Invalid zones (%s) - starting with none", exc)
            zones = []
        self.engine = ThreatEngine(cfg.threats, zones, cfg.care)
        self.fall = build_fall_detector(cfg)
        self.postures: dict = {}
        # v2 privacy: blur mode and masks (dashboard changes persist in state.json)
        self.blur_mode = state.get("blur_people", cfg.privacy.blur_people)
        try:
            self.masks = parse_zones(state.get("masks") if state.get("masks") is not None else cfg.privacy.masks) \
                if (state.get("masks") or cfg.privacy.masks) else []
        except ValueError as exc:
            log.error("Invalid privacy masks (%s) - ignoring", exc)
            self.masks = []
        self._mask_cache: tuple | None = None
        self.anomaly = AnomalyModel(data / "anomaly", cfg.anomaly.window_seconds,
                                    cfg.anomaly.min_training_samples, cfg.anomaly.contamination) \
            if cfg.anomaly.enabled else None
        self.store = EventStore(data, cfg.evidence.retention_days, cfg.evidence.encrypt)
        self.notifier = Notifier(cfg.alerts, secrets)
        self.bus = EventBus()
        # Callables invoked as fn(threat, event_id) for every alert (integrations, benchmarks).
        self.alert_listeners: list = []

        self.armed: bool = bool(state.get("armed", True))
        self._running = False
        self._thread: threading.Thread | None = None
        self._jpeg: bytes | None = None
        self._jpeg_seq = 0
        self._jpeg_cond = threading.Condition()
        self.detections: list = []
        self.threats: list = []
        self._frame_times: deque = deque(maxlen=30)
        self.fps = 0.0
        self.started_at = time.time()
        self.frames = 0
        self._last_telemetry = 0.0
        self._last_prune = 0.0
        # v2 alert clips: rolling pre-alert buffer + open recordings
        self._clip_buf: deque = deque()
        self._clip_jobs: list[dict] = []
        self._clip_lock = threading.Lock()
        log.info("Guardian ready | hardware=%s camera=%s detector=%s armed=%s",
                 "hil" if hil else ("pi" if self.real_hardware else "simulated"), self.camera.name, self.detector.name, self.armed)

    # ------------------------------------------------------------------ state
    def _load_state(self) -> dict:
        try:
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def _save_state(self) -> None:
        state = {"armed": self.armed, "zones": [z.to_dict() for z in self.engine.zones],
                 "blur_people": self.blur_mode, "masks": [m.to_dict() for m in self.masks]}
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
        tmp.replace(self.state_path)

    def set_armed(self, armed: bool) -> None:
        self.armed = bool(armed)
        self._save_state()
        self.bus.publish({"type": "mode", "armed": self.armed})

    def set_privacy(self, blur_people: str | None = None, masks=None) -> dict:
        if blur_people is not None:
            if blur_people not in ("off", "stream", "everywhere"):
                raise ValueError("blur_people must be off, stream or everywhere")
            self.blur_mode = blur_people
        if masks is not None:
            self.masks = parse_zones(masks) if masks else []
            self._mask_cache = None
        self._save_state()
        return self.privacy_state()

    def privacy_state(self) -> dict:
        return {"blur_people": self.blur_mode, "masks": [m.to_dict() for m in self.masks]}

    def set_zones(self, raw) -> list:
        zones = parse_zones(raw)  # raises ValueError on bad input
        self.engine.set_zones(zones)
        self._save_state()
        return zones

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> "Guardian":
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="guardian-pipeline", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=3)
        self.drive.close()
        self.camera.stop()
        for dev in (self.motors, self.distance, self.hil):
            try:
                if dev is not None:
                    dev.close()
            except Exception:
                pass
        self.store.close()

    # ------------------------------------------------------------------ main loop
    def _loop(self) -> None:
        last_seq = -1
        while self._running:
            frame, ts, seq = self.camera.wait_next(last_seq, timeout=1.0)
            if frame is None or seq == last_seq:
                continue
            last_seq = seq
            try:
                self.process(frame)
            except Exception:
                log.exception("Pipeline error (continuing)")
                time.sleep(0.1)

    @property
    def moving(self) -> bool:
        l, r = self.motors.state
        return abs(l) > 0.02 or abs(r) > 0.02

    def process(self, frame: np.ndarray, now: float | None = None) -> list:
        """Run one frame through the whole pipeline. Public so tests can drive it directly."""
        now = time.time() if now is None else now
        self.frames += 1
        self._frame_times.append(now)
        if len(self._frame_times) > 1:
            span = self._frame_times[-1] - self._frame_times[0]
            self.fps = (len(self._frame_times) - 1) / span if span > 0 else 0.0

        if self.masks:
            frame = self._apply_masks(frame)
        moving = self.moving
        mask = self.motion.update(frame)
        if moving:
            self.motion.motion_fraction = 0.0  # ego-motion, not scene motion

        every = max(1, self.cfg.detector.every_n_frames)
        if self.frames % every == 0:
            if isinstance(self.detector, MotionDetector):
                dets = [] if moving else self.detector.detect(frame, mask)
            else:
                dets = self.detector.detect(frame)
            if self.masks:  # nothing inside a privacy mask is ever analysed (any detector)
                dets = [d for d in dets if not any(m.contains(*d.center) for m in self.masks)]
            tracks = self.tracker.update(dets, now)
            self.detections = dets

            tamper = self.tamper.update(frame, moving, now)
            anomaly_result = None
            if self.anomaly is not None and not moving:
                people = [t for t in tracks if t.label == "person"]
                anomaly_result = self.anomaly.observe(
                    now,
                    people=len(people),
                    track_ids=[t.id for t in tracks],
                    motion=self.motion.motion_fraction,
                    speeds=[t.speed() for t in tracks],
                    dwell=max((t.age for t in people), default=0.0),
                )
                if anomaly_result is not None:
                    self.bus.publish({"type": "anomaly", **self.anomaly.status()})
            if self.fall is not None:
                self.postures = self.fall.update(frame, dets, now)
            self.threats = self.engine.evaluate(dets, tracks, tamper, anomaly_result, self.armed, now,
                                                postures=self.postures)
            alerts = [t for t in self.threats if t.alert]
            if alerts:
                annotated = self.annotate(frame, now, evidence=True)
                for t in alerts:
                    self._raise_alert(t, annotated)

        stream_frame = self.annotate(frame, now)
        stream_jpeg = self._publish_frame(stream_frame)
        if self.cfg.evidence.clips and stream_jpeg is not None:
            if self.blur_mode == "stream":  # clips keep evidence detail; live view stays private
                ok, buf = cv2.imencode(".jpg", self.annotate(frame, now, evidence=True),
                                       [cv2.IMWRITE_JPEG_QUALITY, 75])
                ev_jpeg = buf.tobytes() if ok else stream_jpeg
            else:
                ev_jpeg = stream_jpeg
            self._feed_clips(now, ev_jpeg)
        if now - self._last_telemetry >= 0.5:
            self._last_telemetry = now
            self.bus.publish({"type": "telemetry", **self.telemetry(now)})
        if now - self._last_prune > 3600:
            self._last_prune = now
            threading.Thread(target=self.store.prune, daemon=True).start()
        return self.threats

    def _raise_alert(self, threat, annotated: np.ndarray) -> None:
        snap, digest = self.store.save_snapshot(annotated, threat.ts)
        event_id = self.store.add_event(threat, snap, digest)
        log.warning("ALERT #%d [%s %d] %s", event_id, threat.severity, threat.score, threat.message)
        self.notifier.notify(threat, event_id, (snap, self.store.read_file(snap) or b""))
        if self.cfg.evidence.clips:
            self._start_clip(event_id, threat.ts)
        self.bus.publish({"type": "event", "id": event_id, "snapshot": snap, **threat.to_dict()})
        for fn in list(self.alert_listeners):
            try:
                fn(threat, event_id)
            except Exception:
                log.exception("Alert listener failed")
        if self.drive.patrolling and threat.kind != "activity_anomaly":
            self.drive.pause_patrol(20)  # stop and watch

    # ------------------------------------------------------------------ v2 helpers
    def _apply_masks(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        key = (w, h, tuple((m.name, tuple(m.points)) for m in self.masks))
        if self._mask_cache is None or self._mask_cache[0] != key:
            m = np.zeros((h, w), np.uint8)
            for z in self.masks:
                cv2.fillPoly(m, [np.array([[int(x * w), int(y * h)] for x, y in z.points], np.int32)], 255)
            self._mask_cache = (key, m.astype(bool))
        out = frame.copy()
        out[self._mask_cache[1]] = (24, 24, 24)
        return out

    def _start_clip(self, event_id: int, ts: float) -> None:
        with self._clip_lock:
            if len(self._clip_jobs) >= 3:
                return  # bounded: a burst of alerts must not exhaust memory
            pre = [f for t, f in self._clip_buf]
            self._clip_jobs.append({"event_id": event_id, "ts": ts, "frames": pre,
                                    "until": ts + self.cfg.evidence.clip_seconds_after})

    def _feed_clips(self, now: float, jpeg: bytes) -> None:
        done = []
        with self._clip_lock:
            self._clip_buf.append((now, jpeg))
            while self._clip_buf and now - self._clip_buf[0][0] > self.cfg.evidence.clip_seconds_before:
                self._clip_buf.popleft()
            for job in self._clip_jobs:
                job["frames"].append(jpeg)
                if now >= job["until"]:
                    done.append(job)
            self._clip_jobs = [j for j in self._clip_jobs if j not in done]
        for job in done:
            threading.Thread(target=self._save_clip, args=(job,), daemon=True).start()

    def _save_clip(self, job: dict) -> None:
        try:
            dur = self.cfg.evidence.clip_seconds_before + self.cfg.evidence.clip_seconds_after
            fps = max(1.0, len(job["frames"]) / max(dur, 1e-3))
            name = self.store.save_clip(job["event_id"], pack_clip(job["frames"], fps), job["ts"])
            self.bus.publish({"type": "clip", "event_id": job["event_id"], "clip": name})
        except Exception:
            log.exception("Saving clip failed")

    # ------------------------------------------------------------------ rendering
    def annotate(self, frame: np.ndarray, now: float, evidence: bool = False) -> np.ndarray:
        out = frame.copy()
        h, w = out.shape[:2]
        # Privacy: "everywhere" blurs all output; "stream" blurs the live view unless a threat is active.
        blur = self.blur_mode == "everywhere" or (
            self.blur_mode == "stream" and not evidence
            and self.engine.level(now) < self.cfg.threats.alert_threshold)
        if blur:
            for d in self.detections:
                if d.label != "person":
                    continue
                x1, y1 = max(0, int(d.box[0] * w)), max(0, int(d.box[1] * h))
                x2, y2 = min(w, int(d.box[2] * w)), min(h, int(d.box[3] * h))
                if x2 - x1 > 2 and y2 - y1 > 2:
                    roi = out[y1:y2, x1:x2]
                    small = cv2.resize(roi, (max(1, (x2 - x1) // 12), max(1, (y2 - y1) // 12)))
                    out[y1:y2, x1:x2] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
        overlay = out.copy()
        for z in self.engine.zones:
            pts = np.array([[int(x * w), int(y * h)] for x, y in z.points], np.int32)
            cv2.fillPoly(overlay, [pts], (40, 40, 200))
            cv2.polylines(out, [pts], True, (60, 60, 230), 2)
            cv2.putText(out, z.name, tuple(pts[0] + [4, 16]), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 255), 1)
        cv2.addWeighted(overlay, 0.18, out, 0.82, 0, out)

        worst: dict[int, int] = {}
        for t in self.threats:
            if t.track_id is not None:
                worst[t.track_id] = max(worst.get(t.track_id, 0), t.score)
        tracks = {t.id: t for t in self.tracker.tracks.values()}
        for d in self.detections:
            if d.track_id is None:
                continue
            x1, y1, x2, y2 = (int(d.box[0] * w), int(d.box[1] * h), int(d.box[2] * w), int(d.box[3] * h))
            score = worst.get(d.track_id, 0)
            color = SEVERITY_COLORS[severity(score)] if score else (200, 200, 200)
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            tr = tracks.get(d.track_id)
            text = f"{d.label} #{d.track_id} {d.score:.2f}"
            if tr is not None and tr.age >= 1:
                text += f" {int(tr.age)}s"
            ps = self.postures.get(d.track_id)
            if ps is not None and ps.lying:
                text += f" DOWN {int(ps.down_for(now))}s"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(out, (x1, max(0, y1 - th - 6)), (x1 + tw + 6, y1), color, -1)
            cv2.putText(out, text, (x1 + 3, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (15, 15, 15), 1)

        level = int(self.engine.level(now))
        cv2.rectangle(out, (0, 0), (w, 24), (20, 20, 20), -1)
        mode = "ARMED" if self.armed else "DISARMED"
        cv2.putText(out, f"GUARDIAN DRIVE | {mode} | threat {level} | {self.fps:4.1f} fps",
                    (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                    SEVERITY_COLORS[severity(level)] if level >= 35 else (220, 220, 220), 1)
        if self.tamper.state.tampered:
            cv2.rectangle(out, (0, h // 2 - 22), (w, h // 2 + 22), (30, 30, 200), -1)
            cv2.putText(out, f"CAMERA {self.tamper.state.reason.upper()}", (w // 2 - 120, h // 2 + 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        return out

    def _publish_frame(self, frame: np.ndarray) -> bytes | None:
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.cfg.web.stream_quality])
        if not ok:
            return None
        data = buf.tobytes()
        with self._jpeg_cond:
            self._jpeg = data
            self._jpeg_seq += 1
            self._jpeg_cond.notify_all()
        return data

    def wait_jpeg(self, last_seq: int, timeout: float = 1.0) -> tuple[bytes | None, int]:
        with self._jpeg_cond:
            self._jpeg_cond.wait_for(lambda: (self._jpeg_seq != last_seq and self._jpeg is not None)
                                    or not self._running, timeout=timeout)
            return self._jpeg, self._jpeg_seq

    # ------------------------------------------------------------------ status
    def telemetry(self, now: float | None = None) -> dict:
        now = time.time() if now is None else now
        d = self.drive.status()
        return {
            "armed": self.armed,
            "threat_level": int(self.engine.level(now)),
            "fps": round(self.fps, 1),
            "inference_ms": round(getattr(self.detector, "last_ms", 0.0), 1),
            "detector": self.detector.name,
            "camera": self.camera.name,
            "hardware": "hil" if self.hil else ("pi" if self.real_hardware else "simulated"),
            "gpio": self.hil.motor_pins() if self.hil else None,
            "objects": [{"label": x.label, "id": x.track_id, "score": round(x.score, 2)}
                        for x in self.detections if x.track_id is not None],
            "active_threats": [{"kind": t.kind, "score": t.score, "message": t.message}
                               for t in sorted(self.threats, key=lambda t: -t.score)[:5]],
            "tamper": self.tamper.state.reason if self.tamper.state.tampered else "",
            "drive": d.__dict__,
            "anomaly": self.anomaly.status() if self.anomaly else None,
            "care": {
                "enabled": self.fall is not None,
                "pose": bool(self.fall and self.fall.pose),
                "people_down": [{"id": tid, "down_s": int(st.down_for(now)), "source": st.source}
                                for tid, st in self.postures.items() if st.lying],
            },
            "privacy": {"blur_people": self.blur_mode, "masks": len(self.masks)},
            "evidence": self._evidence_head(),
            "uptime_s": int(now - self.started_at),
            "viewers": self.bus.subscribers,
            "sim": self.sim_available,
        }

    def _evidence_head(self) -> dict:
        now = time.monotonic()
        if now - getattr(self, "_ev_head_ts", 0) > 2:
            h = self.store.chain.head()
            self._ev_head = {"entries": h["seq"] if h else 0, "head": h["hash"][:12] if h else "",
                             "key": self.store.chain.fingerprint[:12], "encrypted": self.store.vault.enabled}
            self._ev_head_ts = now
        return self._ev_head

    # ------------------------------------------------------------------ simulator hooks
    @property
    def sim_available(self) -> bool:
        return isinstance(self.camera, SyntheticCamera)

    def sim_action(self, action: str, value: float | None = None) -> bool:
        cam = self.camera if isinstance(self.camera, SyntheticCamera) else None
        if action == "spawn" and cam:
            cam.spawn_person(linger=0)
        elif action == "intruder" and cam:
            cam.spawn_person(linger=45, x_view=0.75)
        elif action == "cover" and cam:
            cam.covered = not cam.covered
        elif action == "fall" and cam:
            cam.spawn_faller()
        elif action == "clear" and cam:
            cam.clear()
        elif action == "obstacle" and self.hil is not None:
            self.hil.set_distance_cm(15.0 if self.hil.distance_cm > 100 else 150.0)
        elif action == "obstacle" and isinstance(self.distance, SimDistance):
            self.distance.distance_cm = 15.0 if self.distance.distance_cm > 100 else 200.0
        else:
            return False
        return True
