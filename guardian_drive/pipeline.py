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
from .hardware import SimDistance, SimMotors, SyntheticCamera, open_camera, open_distance, open_motors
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
        self._secrets = secrets
        self.hil = hil  # MockHardware when running hardware-in-the-loop simulation
        self.real_hardware = use_real_hardware(cfg) if real_hardware is None else real_hardware
        data = cfg.data_path
        self.state_path = data / "state.json"
        state = self._load_state()

        self.motors = motors or open_motors(cfg, self.real_hardware)
        # v3: in simulation, a 2-D world (walls, dock, lidar, battery, IMU) that the motors move through
        self.world = None
        if cfg.autonomy.enabled and isinstance(self.motors, SimMotors):
            from .autonomy import SimWorld
            self.world = SimWorld(self.motors, drain_scale=cfg.autonomy.sim_drain_scale).start()
        if distance is None and self.world is not None:
            from .hardware.autonomy_sensors import WorldDistance
            distance = WorldDistance(self.world)
        self.distance = distance or open_distance(cfg, self.real_hardware)
        self.drive = DriveController(self.motors, self.distance, cfg.drive)
        if self.world is not None:
            heading_fn = self.world.compass_heading_deg
        else:
            heading = getattr(self.motors, "pose", None)
            heading_fn = (lambda: heading()[0]) if heading else None
        self.camera = camera or open_camera(cfg, self.real_hardware, heading_provider=heading_fn)
        self._pending_system: deque = deque(maxlen=50)
        self.nav = self.guard = self.sound = self.backup = None
        self._setup_v3()
        self._setup_v4()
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

    # ------------------------------------------------------------------ v3 setup
    def _setup_v3(self) -> None:
        cfg, a = self.cfg, self.cfg.autonomy
        from .hardware import autonomy_sensors as hs
        if self.world is not None:
            from .autonomy import OccupancyGrid, Navigator, render_tag
            from .autonomy.world import RES
            w = self.world
            self.drive.cliff = hs.SimCliff(w)
            if isinstance(self.camera, SyntheticCamera):
                def overlay(frame, w=w):
                    v = w.dock_in_view()
                    if v:
                        render_tag(frame, *v)
                self.camera.overlay = overlay
            mp = cfg.path(a.map_path)
            grid = OccupancyGrid.load(mp) if mp.is_file() else OccupancyGrid.from_truth(w.grid, RES)
            places = self._places(w.places)
            self.nav = Navigator(self.drive, grid, places, hs.SimOdometry(w).pose, hs.SimLidar(w).scan,
                                 lambda: self.camera.read()[0], hs.SimBattery(w), a, w.pose.as_tuple()).start()
            if a.imu:
                self.guard = hs.MotionGuard(hs.SimIMU(w), self.drive).start()
        elif self.real_hardware and a.enabled:
            self._setup_real_autonomy()
        if self.nav is not None:
            self.nav.listeners.append(self._on_mission)
        # sound events
        if cfg.audio.enabled:
            from .audio import GlassClassifier, MicrophoneSource, SoundMonitor, SyntheticAudio
            glass = None
            gp = cfg.path(cfg.audio.glass_model_path)
            if gp.is_file():
                try:
                    glass = GlassClassifier(gp)
                except Exception as exc:
                    log.warning("Glass model unusable: %s", exc)
            src = None
            if self.real_hardware:
                try:
                    src = MicrophoneSource(cfg.audio.device or None)
                except Exception as exc:
                    log.info("No microphone (%s) - sound events off", exc)
            else:
                src = SyntheticAudio()
            if src is not None:
                self.sound = SoundMonitor(src, glass, on_event=self._on_sound).start()
        # backup alert channels (SMS / LoRa) for when the internet is down
        al = cfg.alerts
        if al.sms_port or al.lora_port:
            from .alerts_backup import AtSerial, BackupAlerts, LoraChannel, Outbox, SmsChannel
            try:
                sms = SmsChannel(AtSerial(al.sms_port), al.sms_numbers) if al.sms_port and al.sms_numbers else None
                lora = LoraChannel(AtSerial(al.lora_port), al.lora_address,
                                   (self._secrets or {}).get("lora_secret", "")) if al.lora_port else None
                self.backup = BackupAlerts(Outbox(cfg.data_path / "outbox.jsonl"), sms, lora)
            except Exception as exc:
                log.error("Backup alert channels unavailable: %s", exc)

    # ------------------------------------------------------------------ v4 setup
    def _setup_v4(self) -> None:
        v4 = self.cfg.v4
        self.investigations: list = []
        self.link = None
        sec = self._secrets or {}
        cams = {c.name: {"place": c.place, "secret": str(sec.get(f"camera_secret_{c.name}", ""))}
                for c in v4.cameras}
        cams = {k: v for k, v in cams.items() if v["secret"]}
        if cams:
            from .camera_link import CameraLink
            self.link = CameraLink(cams)
        self.gps = self.geofence = None
        if v4.gps_port and len(v4.geofence) >= 3:
            try:
                from .hardware.gps import Geofence, GeofenceMonitor, SerialGps
                fence = Geofence([tuple(p) for p in v4.geofence], v4.geofence_buffer_m)
                lifted = (lambda: self.guard.lifted) if self.guard is not None else (lambda: False)
                self.geofence = GeofenceMonitor(fence, self._on_gps_event, lifted)
                self.gps = SerialGps(v4.gps_port).start()
                self.gps.listeners.append(self.geofence.update)
            except Exception as exc:
                log.warning("GPS unavailable: %s", exc)
        self.identity = None
        if v4.puf != "off":
            try:
                self.identity = self._puf_identity(v4)
                log.info("PUF identity %s", self.identity.device_id())
            except Exception as exc:
                log.error("PUF identity unavailable: %s", exc)

    def _puf_identity(self, v4):
        from .security import puf as P
        if v4.puf == "emulated":
            import hashlib as _h
            seed = int.from_bytes(_h.sha256(str(self.cfg.data_path.resolve()).encode()).digest()[:4], "little")
            device = P.EmulatedSramPuf(seed)
        else:
            dump = self.cfg.data_path / "sram_dump.bin"
            device = P.SramDumpPuf(lambda: dump.read_bytes())
        hp = self.cfg.path(v4.puf_helper_path)
        if hp.is_file():
            helper = P.HelperData.from_json(hp.read_text())
            key = P.reconstruct(device, helper)
            if key is None:
                raise RuntimeError("PUF key reconstruction failed - wrong device or helper data")
        else:
            key, helper = P.enrol(device)
            hp.parent.mkdir(parents=True, exist_ok=True)
            hp.write_text(helper.to_json())
        return P.PufIdentity(key)

    def _on_gps_event(self, kind: str, detail: str) -> None:
        from .security.threats import Threat
        if kind == "geofence_return":
            log.info("Back inside the geofence: %s", detail)
            return
        score = 95 if kind == "robot_moving_while_lifted" else 70
        msg = "Robot is being carried away" if score == 95 else "Robot left its geofence"
        self._pending_system.append(Threat(kind, score, f"{msg} - GPS {detail}", "robot"))

    def camera_alert(self, alert: dict):
        """A verified fixed-camera alert: send the robot to look (v4)."""
        from .camera_link import Investigation
        inv = Investigation(alert)
        self.investigations.append(inv)
        self.investigations = self.investigations[-20:]
        self.bus.publish({"type": "investigation", **inv.to_dict()})
        if self.nav is None or alert["place"] not in self.nav.places:
            inv.outcome = "failed"
            return inv
        if self.drive.status().estop:
            inv.outcome = "failed"
            return inv
        self.nav.investigate(alert["place"], f"{alert['camera']}: {alert['kind']}")
        return inv

    def _active_investigation(self):
        for inv in reversed(self.investigations):
            if inv.outcome is None:
                return inv
        return None

    def _investigation_step(self, tracks, now: float) -> list:
        inv = self._active_investigation()
        if inv is None or inv.arrived_at is None:
            return []
        from .security.threats import Threat
        people = [t for t in tracks if t.label == "person"]
        inv.people_seen = max(inv.people_seen, len(people))
        if people:
            inv.outcome = "confirmed"
            self.bus.publish({"type": "investigation", **inv.to_dict()})
            return [Threat("intruder_confirmed", 95,
                           f"Robot confirmed {len(people)} person(s) at {inv.alert['place'].replace('_', ' ')} "
                           f"after {inv.alert['camera']} alert", "person", people[0].id, "", people[0].box, now)]
        if time.time() - inv.arrived_at > self.cfg.v4.look_seconds:
            inv.outcome = "nothing_found"
            log.info("Investigation at %s: nothing found", inv.alert["place"])
            self.bus.publish({"type": "investigation", **inv.to_dict()})
        return []

    def _places(self, defaults: dict) -> dict:
        if not self.cfg.autonomy.places:
            return dict(defaults)
        from .autonomy import Place
        return {p.name: Place(p.name, p.x, p.y, p.theta) for p in self.cfg.autonomy.places}

    def _setup_real_autonomy(self) -> None:
        a = self.cfg.autonomy
        from .hardware import autonomy_sensors as hs
        try:
            if a.cliff_front_pin or a.cliff_rear_pin:
                self.drive.cliff = hs.GpioCliff(a.cliff_front_pin, a.cliff_rear_pin)
        except Exception as exc:
            log.warning("Cliff sensors unavailable: %s", exc)
        if a.imu:
            try:
                self.guard = hs.MotionGuard(hs.MPU6050(a.i2c_bus), self.drive).start()
            except Exception as exc:
                log.warning("IMU unavailable: %s", exc)
        battery = None
        if a.battery_monitor == "ina219":
            try:
                battery = hs.INA219Battery(a.i2c_bus)
            except Exception as exc:
                log.warning("Battery monitor unavailable: %s", exc)
        mp = self.cfg.path(a.map_path)
        if len(a.encoder_pins) != 4 or not mp.is_file() or not a.places:
            log.info("Navigation off (needs wheel encoders, a map at %s and places in [autonomy])", mp)
            return
        try:
            from .autonomy import Navigator, OccupancyGrid
            odom = hs.EncoderOdometry(*a.encoder_pins, ticks_per_m=a.ticks_per_m)
            lidar = hs.RPLidar(a.lidar_port)
            dock = next((p for p in a.places if p.name == "dock_approach"), a.places[0])
            self.nav = Navigator(self.drive, OccupancyGrid.load(mp), self._places({}), odom.pose, lidar.scan,
                                 lambda: self.camera.read()[0], battery, a, (dock.x, dock.y, dock.theta)).start()
        except Exception as exc:
            log.error("Navigation unavailable: %s", exc)

    def _on_sound(self, kind: str, detail: str) -> None:
        from .security.threats import Threat
        score = {"smoke_alarm": 90, "co_alarm": 95, "glass_break": 75, "loud_noise": 40}.get(kind, 40)
        msg = {"smoke_alarm": "Smoke alarm sounding", "co_alarm": "Carbon-monoxide alarm sounding",
               "glass_break": "Glass breaking heard", "loud_noise": "Sudden loud noise"}.get(kind, kind)
        self._pending_system.append(Threat(kind, score, f"{msg} ({detail})", "sound"))

    def _on_mission(self, ev: dict) -> None:
        self.bus.publish({**ev, "type": "mission"})
        inv = self._active_investigation() if hasattr(self, "investigations") else None
        if inv is not None and ev.get("kind") == "investigate":
            if str(ev.get("result", "")).startswith("arrived"):
                inv.arrived_at = time.time()
            else:
                inv.outcome = "failed"

    def _system_threats(self, now: float) -> list:
        from .security.threats import Threat
        out = []
        while self._pending_system:
            t = self._pending_system.popleft()
            t.ts = now
            out.append(t)
        if self.guard is not None:
            if self.guard.lifted:
                out.append(Threat("robot_lifted", 85, "Robot was picked up - possible theft", "robot", ts=now))
            if self.guard.tipped:
                out.append(Threat("robot_tipped", 65, "Robot has tipped over", "robot", ts=now))
        if self.nav is not None and self.nav.battery is not None:
            b = self.nav.battery
            if b.percent < 10 and not b.charging:
                out.append(Threat("battery_low", 45, f"Battery critically low ({b.percent:.0f}%)", "robot", ts=now))
        return out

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
        for comp in (self.nav, self.guard, self.sound, self.world, getattr(self, "gps", None)):
            if comp is not None:
                try:
                    comp.stop()
                except Exception:
                    pass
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
            system = self._system_threats(now) + self._investigation_step(tracks, now)
            self.threats = self.engine.evaluate(dets, tracks, tamper, anomaly_result, self.armed, now,
                                                postures=self.postures, system=system)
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
        if self.nav is not None and self.nav.mission is not None and \
                threat.kind not in ("activity_anomaly", "battery_low", "loud_noise"):
            self.nav.pause(20)
        if self.backup is not None:
            threading.Thread(target=self._backup_send, args=(threat, event_id), daemon=True).start()

    def _backup_send(self, threat, event_id: int) -> None:
        from .alerts_backup import internet_ok
        if not internet_ok():
            used = self.backup.handle_offline(threat, event_id)
            log.warning("Internet down - alert #%d sent via %s and queued", event_id, ", ".join(used) or "nothing")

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
            "nav": self.nav.status() if self.nav else None,
            "sound": None if self.sound is None else {
                "level_db": round(self.sound.level_db, 1),
                "events": [{"ts": t, "kind": k} for t, k in self.sound.events[-5:]]},
            "imu": None if self.guard is None else {"lifted": self.guard.lifted, "tipped": self.guard.tipped,
                                                    "impacts": self.guard.impacts},
            "investigation": (self.investigations[-1].to_dict() if self.investigations else None),
            "identity": self.identity.device_id() if self.identity else None,
            "gps": None if self.geofence is None or self.geofence.last is None else {
                "lat": round(self.geofence.last.lat, 6), "lon": round(self.geofence.last.lon, 6),
                "outside": self.geofence.outside},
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
        elif action in ("smoke", "co", "glass", "loud") and self.sound is not None and \
                hasattr(self.sound.source, "inject"):
            self.sound.source.inject({"smoke": "smoke_alarm", "co": "co_alarm", "glass": "glass",
                                      "loud": "loud"}[action])
        elif action == "lift" and self.world is not None:
            self.world.lifted = not self.world.lifted
        elif action == "tip" and self.world is not None:
            self.world.tilt_deg = 0.0 if self.world.tilt_deg else 60.0
        elif action == "battery_low" and self.world is not None:
            self.world.battery_pct = 15.0
        elif action == "fall" and cam:
            cam.spawn_faller()
        elif action == "clear" and cam:
            cam.clear()
        elif action == "obstacle" and self.world is not None:
            self.world.toggle_obstacle()
        elif action == "obstacle" and self.hil is not None:
            self.hil.set_distance_cm(15.0 if self.hil.distance_cm > 100 else 150.0)
        elif action == "obstacle" and isinstance(self.distance, SimDistance):
            self.distance.distance_cm = 15.0 if self.distance.distance_cm > 100 else 200.0
        else:
            return False
        return True
