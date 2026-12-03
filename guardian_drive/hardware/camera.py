"""Camera sources.

All cameras run a background thread that keeps only the latest frame, so slow
consumers (the AI) never build up lag - they always see "now".

Backends:
  * Picamera2Camera  - Raspberry Pi Camera Module (libcamera stack, Pi OS Bookworm)
  * OpenCVCamera     - USB webcam, laptop webcam, or a video file (loops)
  * SyntheticCamera  - generated scene with walking people, for demos and tests
"""
from __future__ import annotations

import logging
import math
import random
import threading
import time
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

log = logging.getLogger(__name__)


class Camera:
    """Base class: subclasses implement `_capture()` returning a BGR frame or None."""

    name = "camera"

    def __init__(self, width: int, height: int, fps: int, rotate_180: bool = False) -> None:
        self.width, self.height, self.fps = width, height, fps
        self.rotate_180 = rotate_180
        self._frame: np.ndarray | None = None
        self._ts = 0.0
        self._seq = 0
        self._cond = threading.Condition()
        self._running = False
        self._thread: threading.Thread | None = None
        self.frames_captured = 0
        self.errors = 0

    # -- subclass hooks -------------------------------------------------
    def _open(self) -> None: ...
    def _capture(self) -> np.ndarray | None: raise NotImplementedError
    def _close(self) -> None: ...

    # -- public API -----------------------------------------------------
    def start(self) -> "Camera":
        self._open()
        self._running = True
        self._thread = threading.Thread(target=self._loop, name=f"{self.name}-capture", daemon=True)
        self._thread.start()
        log.info("Camera started: %s %dx%d@%d", self.name, self.width, self.height, self.fps)
        return self

    def _loop(self) -> None:
        period = 1.0 / max(1, self.fps)
        while self._running:
            t0 = time.monotonic()
            try:
                frame = self._capture()
            except Exception:  # keep the robot alive if the camera hiccups
                log.exception("Camera capture failed")
                frame = None
            if frame is None:
                self.errors += 1
                time.sleep(0.2)
                continue
            if self.rotate_180:
                frame = cv2.rotate(frame, cv2.ROTATE_180)
            with self._cond:
                self._frame = frame
                self._ts = time.time()
                self._seq += 1
                self.frames_captured += 1
                self._cond.notify_all()
            sleep = period - (time.monotonic() - t0)
            if sleep > 0:
                time.sleep(sleep)

    def read(self) -> tuple[np.ndarray | None, float, int]:
        """Latest frame (no copy - treat as read-only), its timestamp and sequence number."""
        with self._cond:
            return self._frame, self._ts, self._seq

    def wait_next(self, last_seq: int, timeout: float = 1.0) -> tuple[np.ndarray | None, float, int]:
        """Block until a frame newer than `last_seq` arrives (or timeout)."""
        with self._cond:
            self._cond.wait_for(lambda: (self._seq != last_seq and self._frame is not None)
                               or not self._running, timeout=timeout)
            return self._frame, self._ts, self._seq

    def stop(self) -> None:
        self._running = False
        with self._cond:
            self._cond.notify_all()
        if self._thread:
            self._thread.join(timeout=2)
        self._close()


class Picamera2Camera(Camera):
    name = "picamera2"

    def _open(self) -> None:
        from picamera2 import Picamera2  # type: ignore

        self._cam = Picamera2()
        # "RGB888" in picamera2 is BGR byte order in memory - exactly what OpenCV wants.
        config = self._cam.create_video_configuration(
            main={"size": (self.width, self.height), "format": "RGB888"},
            controls={"FrameRate": self.fps},
        )
        self._cam.configure(config)
        self._cam.start()

    def _capture(self) -> np.ndarray | None:
        return self._cam.capture_array("main")

    def _close(self) -> None:
        try:
            self._cam.stop()
            self._cam.close()
        except Exception:
            pass


class OpenCVCamera(Camera):
    name = "opencv"

    def __init__(self, source: int | str, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.source = source
        self._is_file = isinstance(source, str) and not source.isdigit()

    def _open(self) -> None:
        src = int(self.source) if isinstance(self.source, str) and self.source.isdigit() else self.source
        self._cap = cv2.VideoCapture(src)
        if not self._is_file:
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self._cap.set(cv2.CAP_PROP_FPS, self.fps)
        if not self._cap.isOpened():
            raise RuntimeError(f"Could not open camera/video source {self.source!r}")

    def _capture(self) -> np.ndarray | None:
        ok, frame = self._cap.read()
        if not ok and self._is_file:  # loop video files for demos
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self._cap.read()
        if not ok:
            return None
        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            frame = cv2.resize(frame, (self.width, self.height))
        return frame

    def _close(self) -> None:
        self._cap.release()


# ----------------------------------------------------------------------------
# Synthetic scene
# ----------------------------------------------------------------------------

@dataclass
class Actor:
    """A simulated person walking through the scene (in panorama coordinates)."""
    x: float
    y: float          # feet position, 0..1 of frame height
    vx: float         # panorama px / s
    height: float     # fraction of frame height
    shirt: tuple[int, int, int]
    born: float
    linger_until: float = 0.0
    label: str = "person"
    fall_at: float = 0.0          # v2: time the actor collapses (0 = never)

    def fall_progress(self, now: float) -> float:
        if not self.fall_at or now < self.fall_at:
            return 0.0
        return min(1.0, (now - self.fall_at) / 0.6)


class SyntheticCamera(Camera):
    """Renders a 360-degree 'room' panorama; the view pans with the simulated heading.

    People walk in at random intervals, sometimes stopping to linger (to trigger
    loitering rules). The true positions are exposed through `ground_truth()` so
    the simulated detector can stand in for the neural network in tests.
    """

    name = "synthetic"
    PANORAMA_FACTOR = 4  # panorama is 4 frames wide = 360 degrees

    def __init__(self, *args, heading_provider: Callable[[], float] | None = None,
                 seed: int | None = None, auto_spawn: bool = True, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.heading_provider = heading_provider or (lambda: 0.0)
        self.overlay = None  # v3: callable(frame) drawing extra world objects (e.g. the dock tag)
        self.rng = random.Random(seed)
        self.auto_spawn = auto_spawn
        self.actors: list[Actor] = []
        self.covered = False
        self._lock = threading.Lock()
        self._next_spawn = time.time() + 3
        self._t0 = time.time()
        self._pano = self._build_panorama()
        self._noise = np.repeat(np.random.default_rng(seed).integers(0, 6, (self.height, self.width, 1), dtype=np.uint8), 3, axis=2)

    def _build_panorama(self) -> np.ndarray:
        w, h = self.width * self.PANORAMA_FACTOR, self.height
        pano = np.zeros((h, w, 3), np.uint8)
        horizon = int(h * 0.55)
        # wall gradient + floor
        for y in range(horizon):
            v = 70 + int(40 * y / horizon)
            pano[y, :] = (v + 10, v + 5, v)
        pano[horizon:, :] = (55, 62, 68)
        for x in range(0, w, 80):  # floor boards
            cv2.line(pano, (x, horizon), (x - 60, h), (48, 54, 60), 1)
        rng = random.Random(7)
        # doors, windows, shelves spread around the room
        for i in range(self.PANORAMA_FACTOR):
            ox = i * self.width
            dx = ox + rng.randint(40, self.width - 200)
            cv2.rectangle(pano, (dx, int(h * 0.18)), (dx + 110, horizon + 4), (40, 60, 92), -1)
            cv2.circle(pano, (dx + 95, int(h * 0.38)), 5, (90, 160, 200), -1)
            wx = ox + (dx - ox + 230) % (self.width - 160)
            cv2.rectangle(pano, (wx, int(h * 0.12)), (wx + 140, int(h * 0.34)), (150, 120, 90), -1)
            cv2.rectangle(pano, (wx, int(h * 0.12)), (wx + 140, int(h * 0.34)), (200, 200, 200), 3)
            cv2.line(pano, (wx + 70, int(h * 0.12)), (wx + 70, int(h * 0.34)), (200, 200, 200), 2)
            cv2.putText(pano, ["N", "E", "S", "W"][i], (ox + self.width // 2 - 8, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (180, 190, 200), 2)
        return pano

    # -- scenario controls (used by the dashboard's simulator panel and tests) --
    def spawn_person(self, linger: float = 0.0, x_view: float | None = None) -> None:
        """Add a person. With x_view (0..1) they appear in the current view."""
        now = time.time()
        pano_w = self.width * self.PANORAMA_FACTOR
        offset = self._view_offset()
        with self._lock:
            if x_view is None:
                side = self.rng.choice([-1, 1])
                x = offset + (-60 if side > 0 else self.width + 60)
                vx = side * self.rng.uniform(45, 80)
            else:
                x = offset + x_view * self.width
                vx = self.rng.choice([-1, 1]) * self.rng.uniform(25, 45)
            self.actors.append(Actor(
                x=x % pano_w, y=self.rng.uniform(0.82, 0.95), vx=vx,
                height=self.rng.uniform(0.45, 0.6),
                shirt=self.rng.choice([(40, 40, 160), (120, 70, 30), (30, 110, 40), (90, 90, 90)]),
                born=now, linger_until=now + linger if linger else 0.0,
            ))

    def spawn_faller(self, walk_seconds: float = 2.5, x_view: float = 0.35) -> None:
        """A person walks in, collapses after `walk_seconds` and stays down (care-mode scenario)."""
        self.spawn_person(linger=0, x_view=x_view)
        now = time.time()
        with self._lock:
            a = self.actors[-1]
            a.vx = 30.0 if x_view < 0.5 else -30.0
            a.fall_at = now + walk_seconds
            a.born = now - 0.0
            a.linger_until = now + 600  # stays in the scene

    def clear(self) -> None:
        with self._lock:
            self.actors.clear()

    def _view_offset(self) -> int:
        heading = self.heading_provider() % 360
        return int(heading / 360 * self.width * self.PANORAMA_FACTOR)

    def _step(self, now: float, dt: float) -> None:
        pano_w = self.width * self.PANORAMA_FACTOR
        if self.auto_spawn and now >= self._next_spawn:
            linger = self.rng.choice([0, 0, 0, 30])
            self.spawn_person(linger=linger)
            self._next_spawn = now + self.rng.uniform(15, 35)
        with self._lock:
            keep = []
            for a in self.actors:
                if a.fall_at and now >= a.fall_at:
                    pass  # on the floor: no movement
                elif a.linger_until and now < a.linger_until and now - a.born > 2.5:
                    a.x += math.sin(now * 1.3) * 8 * dt  # shuffle in place
                else:
                    a.x += a.vx * dt
                if now - a.born < 60 or (a.fall_at and now - a.born < 600):
                    keep.append(a)
                a.x %= pano_w
            self.actors = keep

    def _actor_box(self, a: Actor, offset: int) -> tuple[int, int, int, int] | None:
        pano_w = self.width * self.PANORAMA_FACTOR
        x = (a.x - offset) % pano_w
        if x > pano_w / 2:
            x -= pano_w
        h = a.height * self.height
        w = h * 0.38
        p = a.fall_progress(time.time())
        if p > 0:  # collapse: box morphs from standing to lying, feet stay on the floor
            w = w + (h * 0.95 - w) * p
            h = h + (h * 0.26 - h) * p
        x1, x2 = int(x - w / 2), int(x + w / 2)
        y2 = int(a.y * self.height)
        y1 = int(y2 - h)
        if x2 < 0 or x1 > self.width:
            return None
        return x1, y1, x2, y2

    def ground_truth(self) -> list[tuple[str, float, tuple[float, float, float, float]]]:
        """[(label, score, (x1,y1,x2,y2) normalised)] for actors visible in the current view."""
        if self.covered:
            return []
        offset = self._view_offset()
        out = []
        with self._lock:
            for a in self.actors:
                box = self._actor_box(a, offset)
                if box is None:
                    continue
                x1, y1, x2, y2 = box
                x1c, x2c = max(0, x1), min(self.width, x2)
                if x2c - x1c < (x2 - x1) * 0.35:
                    continue  # mostly out of frame
                out.append((a.label, 0.9, (x1c / self.width, y1 / self.height,
                                           x2c / self.width, y2 / self.height)))
        return out

    def _capture(self) -> np.ndarray | None:
        now = time.time()
        dt = 1.0 / max(1, self.fps)
        self._step(now, dt)
        if self.covered:
            frame = np.full((self.height, self.width, 3), 8, np.uint8)
            frame += self._noise
            return frame
        offset = self._view_offset()
        pano = self._pano
        idx = (np.arange(self.width) + offset) % pano.shape[1]
        frame = pano[:, idx].copy()
        with self._lock:
            actors = list(self.actors)
        for a in sorted(actors, key=lambda a: a.y):
            box = self._actor_box(a, offset)
            if box is None:
                continue
            x1, y1, x2, y2 = box
            w, h = x2 - x1, y2 - y1
            cx = (x1 + x2) // 2
            if a.fall_progress(now) > 0.5:  # lying figure
                cy = (y1 + y2) // 2
                cv2.line(frame, (x1 + int(w * 0.55), cy), (x2, cy - h // 6), (40, 35, 30), max(2, h // 5))
                cv2.line(frame, (x1 + int(w * 0.55), cy), (x2, cy + h // 6), (40, 35, 30), max(2, h // 5))
                cv2.rectangle(frame, (x1 + int(w * 0.16), y1 + h // 6), (x1 + int(w * 0.58), y2 - h // 6), a.shirt, -1)
                cv2.circle(frame, (x1 + int(w * 0.08), cy), max(4, int(h * 0.32)), (120, 150, 190), -1)
                continue
            stride = math.sin((now - a.born) * 6) * w * 0.18 if a.linger_until < now else 0
            # legs, body, arms, head
            cv2.line(frame, (cx - w // 6, y1 + int(h * 0.55)), (int(cx - w // 6 - stride), y2), (40, 35, 30), max(2, w // 7))
            cv2.line(frame, (cx + w // 6, y1 + int(h * 0.55)), (int(cx + w // 6 + stride), y2), (40, 35, 30), max(2, w // 7))
            cv2.rectangle(frame, (cx - w // 3, y1 + int(h * 0.18)), (cx + w // 3, y1 + int(h * 0.58)), a.shirt, -1)
            cv2.line(frame, (cx - w // 3, y1 + int(h * 0.22)), (int(cx - w // 2 + stride / 2), y1 + int(h * 0.52)), a.shirt, max(2, w // 9))
            cv2.line(frame, (cx + w // 3, y1 + int(h * 0.22)), (int(cx + w // 2 - stride / 2), y1 + int(h * 0.52)), a.shirt, max(2, w // 9))
            cv2.circle(frame, (cx, y1 + int(h * 0.09)), max(4, int(h * 0.085)), (120, 150, 190), -1)
        if self.overlay is not None:
            try:
                self.overlay(frame)
            except Exception:
                pass
        frame = cv2.add(frame, self._noise)
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(frame, f"SIM CAM  {ts}", (10, self.height - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)
        return frame


def open_camera(cfg, real_hardware: bool, heading_provider=None) -> Camera:
    """Pick a camera backend from config, falling back gracefully."""
    c = cfg.camera
    backend = c.backend.lower()
    common = dict(width=c.width, height=c.height, fps=c.fps, rotate_180=c.rotate_180)
    if backend == "auto":
        backend = "picamera2" if real_hardware else "synthetic"
    if backend == "picamera2":
        try:
            return Picamera2Camera(**common).start()
        except Exception as exc:
            log.warning("Pi camera unavailable (%s); trying OpenCV device %s", exc, c.device)
            backend = "opencv"
    if backend == "opencv":
        try:
            return OpenCVCamera(c.device, **common).start()
        except Exception as exc:
            log.warning("OpenCV camera unavailable (%s); using the synthetic scene", exc)
    return SyntheticCamera(heading_provider=heading_provider, **common).start()
