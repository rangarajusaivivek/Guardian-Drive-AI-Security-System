"""Visual docking with an AprilTag (v3).

A 36h11 AprilTag (id 0, 16 cm) is fixed above the charging contacts. Docking:

  1. the navigator drives to the "dock_approach" place (about 0.8 m in front of the dock);
  2. SEARCH - turn slowly until the tag is seen;
  3. SERVO  - steer to keep the tag centred, drive forward, slowing as the tag grows;
  4. CREEP  - last few centimetres blind (the tag fills/leaves the view up close);
  5. DOCKED - when the charger reports current (INA219) or the simulator reports contact.
     If contact doesn't happen, back off and retry (up to 3 times).

Print a tag: python -c "import cv2;d=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11);cv2.imwrite('dock_tag.png',cv2.aruco.generateImageMarker(d,0,800))"
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import cv2
import numpy as np

TAG_ID = 0
TAG_SIZE_M = 0.16


@dataclass
class TagObservation:
    cx: float        # tag centre, 0..1 of frame width
    cy: float
    size_px: float   # mean side length in pixels
    frame_w: int

    def bearing(self, hfov_deg: float = 62.0) -> float:
        """Radians, positive = tag is to the left."""
        f = (self.frame_w / 2) / math.tan(math.radians(hfov_deg / 2))
        return -math.atan2((self.cx - 0.5) * self.frame_w, f)

    def distance(self, hfov_deg: float = 62.0) -> float:
        f = (self.frame_w / 2) / math.tan(math.radians(hfov_deg / 2))
        return TAG_SIZE_M * f / max(1.0, self.size_px)


class TagDetector:
    def __init__(self, tag_id: int = TAG_ID) -> None:
        d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        self.detector = cv2.aruco.ArucoDetector(d, cv2.aruco.DetectorParameters())
        self.tag_id = tag_id

    def detect(self, frame_bgr: np.ndarray) -> TagObservation | None:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.detector.detectMarkers(gray)
        if ids is None:
            return None
        for c, i in zip(corners, ids.ravel()):
            if int(i) == self.tag_id:
                pts = c.reshape(4, 2)
                side = float(np.mean([np.linalg.norm(pts[k] - pts[(k + 1) % 4]) for k in range(4)]))
                h, w = gray.shape
                return TagObservation(float(pts[:, 0].mean() / w), float(pts[:, 1].mean() / h), side, w)
        return None


def render_tag(frame: np.ndarray, bearing: float, distance: float, hfov_deg: float = 62.0) -> None:
    """Simulator: draw the dock tag into a synthetic frame as a pinhole camera would see it."""
    h, w = frame.shape[:2]
    f = (w / 2) / math.tan(math.radians(hfov_deg / 2))
    size = int(TAG_SIZE_M * f / max(0.05, distance))
    if size < 12:
        return
    cx = int(w / 2 - f * math.tan(bearing))
    cy = int(h * 0.62)
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    tag = cv2.aruco.generateImageMarker(d, TAG_ID, size)
    border = max(2, size // 8)
    tag = cv2.copyMakeBorder(tag, border, border, border, border, cv2.BORDER_CONSTANT, value=255)
    tag = cv2.cvtColor(tag, cv2.COLOR_GRAY2BGR)
    th, tw = tag.shape[:2]
    x1, y1 = cx - tw // 2, cy - th // 2
    fx1, fy1, fx2, fy2 = max(0, x1), max(0, y1), min(w, x1 + tw), min(h, y1 + th)
    if fx2 > fx1 and fy2 > fy1:
        frame[fy1:fy2, fx1:fx2] = tag[fy1 - y1:fy2 - y1, fx1 - x1:fx2 - x1]
    # the charging dock below the tag
    cv2.rectangle(frame, (cx - tw // 2, min(h - 1, y1 + th)), (cx + tw // 2, min(h - 1, y1 + th + th // 3)),
                  (60, 60, 60), -1)


class DockingController:
    """Produces wheel commands from tag observations. Call `step` ~10x per second."""

    def __init__(self, max_speed: float = 0.35) -> None:
        self.state = "idle"
        self.max_speed = max_speed
        self.retries = 0
        self._t_state = time.monotonic()
        self.last_obs: TagObservation | None = None

    def start(self) -> None:
        self._set("search")
        self.retries = 0

    def abort(self) -> None:
        self._set("idle")

    def _set(self, s: str) -> None:
        self.state = s
        self._t_state = time.monotonic()

    def step(self, obs: TagObservation | None, charging: bool) -> tuple[float, float]:
        t = time.monotonic() - self._t_state
        if charging and self.state not in ("idle",):
            self._set("docked")
        s = self.state
        if s in ("idle", "docked", "failed"):
            return 0.0, 0.0
        if s == "search":
            if obs is not None:
                self._set("servo")
                return 0.0, 0.0
            if t > 20:
                self._set("failed")
                return 0.0, 0.0
            return -0.45, 0.45  # spin left slowly
        if s == "servo":
            if obs is None:
                if self.last_obs is not None and self.last_obs.distance() < 0.45:
                    self._set("creep")  # too close to see the whole tag: finish blind
                elif t > 3:
                    self._set("search")
                return 0.0, 0.0
            self.last_obs = obs
            b, d = obs.bearing(), obs.distance()
            turn = max(-0.5, min(0.5, 2.2 * b))
            fwd = 0.0 if abs(b) > 0.25 else max(0.25, min(0.7, d * 0.8))
            if d < 0.38:
                self._set("creep")
            return (fwd - turn) * self.max_speed / 0.7, (fwd + turn) * self.max_speed / 0.7
        if s == "creep":
            if t > 3.0:
                self._set("backoff")
            return 0.5 * self.max_speed, 0.5 * self.max_speed
        if s == "backoff":
            if t > 1.2:
                self.retries += 1
                self._set("search" if self.retries < 3 else "failed")
            return -0.6 * self.max_speed, -0.6 * self.max_speed
        return 0.0, 0.0
