"""Posture and fall detection (v2, "care mode").

Two independent signals decide whether a tracked person is lying down:

  1. Pose: MoveNet Lightning (17 keypoints) runs on each person's crop. If the
     shoulders and hips are confidently found, the torso angle decides:
     a torso within ~35 degrees of horizontal is "lying".
  2. Shape: without a confident pose (or without the model), the person's
     bounding box is used: wider than tall (in pixels) means lying.

v3: when models/fall_gbm.json is present, a learned classifier (fall_model.py, trained on the
GMDCSA-24 real-video dataset) decides "possible fall" from the last 2 s of motion instead of the
hand-written rule below. Rest zones (bed, sofa) suppress care alerts where lying down is normal.

From the per-track posture history, two events are derived:

  * fall_detected - the person was upright and became lying within
    `fall_window_seconds`, with the top of their box dropping fast. Immediate.
  * person_down   - the person has stayed lying for `down_seconds`. This is the
    one that matters for someone living alone: they fell and did not get up.

Nothing here is a medical device; it is an assistive alert.
"""
from __future__ import annotations

import logging
import math
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

# MoveNet keypoint indices
L_SHOULDER, R_SHOULDER, L_HIP, R_HIP = 5, 6, 11, 12
KEYPOINT_NAMES = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder", "l_elbow",
                  "r_elbow", "l_wrist", "r_wrist", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle"]


@dataclass
class Pose:
    keypoints: np.ndarray      # (17, 3): y, x (frame-normalised), score
    torso_angle: float | None  # degrees from vertical; None if not confident

    @property
    def confident(self) -> bool:
        return self.torso_angle is not None


class PoseEstimator:
    """MoveNet single-pose on a person crop."""

    name = "movenet"

    def __init__(self, model_path: Path, threads: int = 2, min_keypoint_score: float = 0.3) -> None:
        from .detector import _load_interpreter

        self.interpreter = _load_interpreter(str(model_path), threads)
        self.interpreter.allocate_tensors()
        inp = self.interpreter.get_input_details()[0]
        self._in = inp["index"]
        self._dtype = inp["dtype"]
        self.size = int(inp["shape"][1])
        self._out = self.interpreter.get_output_details()[0]["index"]
        self.min_score = min_keypoint_score
        self.last_ms = 0.0
        log.info("Pose model loaded: %s (%dx%d)", model_path.name, self.size, self.size)

    def estimate(self, frame_bgr: np.ndarray, box: tuple[float, float, float, float]) -> Pose:
        t0 = time.perf_counter()
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = box[0] * w, box[1] * h, box[2] * w, box[3] * h
        # square crop around the box with 20 % margin, so a lying person isn't squashed
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        side = max(x2 - x1, y2 - y1) * 1.2
        sx1, sy1 = int(cx - side / 2), int(cy - side / 2)
        s = max(2, int(side))
        crop = np.zeros((s, s, 3), np.uint8)
        fx1, fy1 = max(0, sx1), max(0, sy1)
        fx2, fy2 = min(w, sx1 + s), min(h, sy1 + s)
        if fx2 > fx1 and fy2 > fy1:
            crop[fy1 - sy1:fy2 - sy1, fx1 - sx1:fx2 - sx1] = frame_bgr[fy1:fy2, fx1:fx2]
        rgb = cv2.cvtColor(cv2.resize(crop, (self.size, self.size)), cv2.COLOR_BGR2RGB)
        tensor = (rgb.astype(np.float32) if self._dtype == np.float32 else rgb.astype(self._dtype))[None]
        self.interpreter.set_tensor(self._in, tensor)
        self.interpreter.invoke()
        kp = self.interpreter.get_tensor(self._out)[0, 0].copy()  # (17, 3) y, x, score in crop coords
        kp[:, 0] = (sy1 + kp[:, 0] * s) / h
        kp[:, 1] = (sx1 + kp[:, 1] * s) / w
        self.last_ms = (time.perf_counter() - t0) * 1000
        return Pose(kp, torso_angle(kp, w, h, self.min_score))


def torso_angle(kp: np.ndarray, frame_w: int, frame_h: int, min_score: float = 0.3) -> float | None:
    """Angle of the shoulder-midpoint -> hip-midpoint line from vertical, in pixels (0 = upright)."""
    need = (L_SHOULDER, R_SHOULDER, L_HIP, R_HIP)
    if min(kp[i, 2] for i in need) < min_score:
        return None
    sy, sx = (kp[L_SHOULDER, :2] + kp[R_SHOULDER, :2]) / 2
    hy, hx = (kp[L_HIP, :2] + kp[R_HIP, :2]) / 2
    dx, dy = (hx - sx) * frame_w, (hy - sy) * frame_h
    if math.hypot(dx, dy) < 4:  # too small to judge
        return None
    return math.degrees(math.atan2(abs(dx), abs(dy)))


def box_lying(box: tuple[float, float, float, float], frame_w: int, frame_h: int, ratio: float = 1.15) -> bool:
    bw, bh = (box[2] - box[0]) * frame_w, (box[3] - box[1]) * frame_h
    return bw > bh * ratio


@dataclass
class PostureState:
    track_id: int
    lying: bool = False
    lying_since: float | None = None
    fell_at: float | None = None          # set when an upright->lying transition looked like a fall
    fall_alerted: bool = False            # one "possible fall" alert per episode
    source: str = "box"                   # "pose" or "box"
    torso_angle: float | None = None
    history: deque = field(default_factory=lambda: deque(maxlen=90))   # (t, lying, top_y, height)
    motion: deque = field(default_factory=lambda: deque(maxlen=40))    # (t, box, angle, score) for the model
    model_hits: int = 0
    fall_prob: float = 0.0
    in_rest_zone: bool = False
    visible: bool = True
    last_seen: float = 0.0
    last_foot: tuple = (0.0, 0.0)

    def down_for(self, now: float) -> float:
        return now - self.lying_since if self.lying and self.lying_since else 0.0


class FallDetector:
    def __init__(self, pose: PoseEstimator | None = None, lying_angle: float = 55.0,
                 confirm_frames: int = 3, fall_window_seconds: float = 2.0, max_pose_per_frame: int = 3,
                 drop_fraction: float = 0.25, box_ratio: float = 1.15, model=None, rest_zones=None) -> None:
        self.pose = pose
        self.model = model                  # FallClassifier or None (rule-based fallback)
        self.rest_zones = rest_zones or []  # zones where lying down is normal (bed, sofa)
        self.drop_fraction = drop_fraction  # top of the box must drop by this share of the upright height
        self.box_ratio = box_ratio          # width/height above which a box counts as lying
        self.lying_angle = lying_angle      # torso angle from vertical above which we call it lying
        self.confirm = confirm_frames
        self.fall_window = fall_window_seconds
        self.max_pose = max_pose_per_frame
        self.states: dict[int, PostureState] = {}

    def _classify(self, frame, det, w, h) -> tuple[bool, str, float | None]:
        """Returns (lying, source, torso angle)."""
        if self.pose is not None:
            try:
                p = self.pose.estimate(frame, det.box)
                if p.confident:
                    return p.torso_angle >= self.lying_angle, "pose", p.torso_angle
            except Exception:
                log.exception("Pose estimation failed")
        return box_lying(det.box, w, h, self.box_ratio), "box", None

    def update(self, frame: np.ndarray, detections, now: float | None = None) -> dict[int, PostureState]:
        now = time.time() if now is None else now
        h, w = frame.shape[:2]
        people = [d for d in detections if d.label == "person" and d.track_id is not None]
        people.sort(key=lambda d: -d.area)  # largest (closest) first when limiting pose calls
        seen = set()
        for i, det in enumerate(people):
            if det.track_id not in self.states:
                self.states[det.track_id] = self._inherit(det, now) or PostureState(det.track_id)
            st = self.states[det.track_id]
            seen.add(det.track_id)
            st.visible, st.last_seen = True, now
            st.last_foot = ((det.box[0] + det.box[2]) / 2, det.box[3])
            if i < self.max_pose or self.pose is None:
                lying_now, src, angle = self._classify(frame, det, w, h)
            else:
                lying_now, src, angle = box_lying(det.box, w, h, self.box_ratio), "box", None
            st.source, st.torso_angle = src, angle
            st.history.append((now, lying_now, det.box[1], det.box[3] - det.box[1]))
            st.motion.append((now, det.box, angle, det.score))
            fx, fy = (det.box[0] + det.box[2]) / 2, det.box[3]
            st.in_rest_zone = any(z.contains(fx, fy) for z in self.rest_zones)
            fire = False
            if self.model is not None:
                from .fall_model import decide, window_features
                f = window_features(list(st.motion), w, h, now)
                st.fall_prob = self.model.proba(f) if f is not None else 0.0
                fire, st.model_hits = decide(st.fall_prob, st.model_hits, self.model.threshold)
            recent = [x[1] for x in list(st.history)[-self.confirm:]]
            confirmed_lying = len(recent) >= self.confirm and all(recent)
            confirmed_up = len(recent) >= self.confirm and not any(recent)
            if self.model is not None and fire and st.fell_at is None and not st.in_rest_zone:
                st.fell_at = now  # learned classifier: 2 consecutive windows above threshold
                if not st.lying:
                    st.lying, st.lying_since = True, now
            if confirmed_lying and not st.lying:
                st.lying, st.lying_since = True, now
                if self.model is None and not st.in_rest_zone:
                    st.fell_at = now if self._looks_like_fall(st, now) else None
            elif confirmed_up and st.lying:
                st.lying, st.lying_since, st.fell_at, st.fall_alerted = False, None, None, False
        for tid in [t for t in self.states if t not in seen]:
            st = self.states[tid]
            st.visible = False
            # A person who fell and then vanished (people lying on the floor are often not detected)
            # is remembered for 2 minutes so "person down" can still escalate; others for 10 s.
            keep = 120 if st.fell_at is not None else 10
            if now - st.last_seen > keep:
                del self.states[tid]
        return self.states

    def _inherit(self, det, now: float) -> PostureState | None:
        """Re-identification: a new track right where a person vanished <1 s ago continues their history."""
        fx, fy = (det.box[0] + det.box[2]) / 2, det.box[3]
        best, best_d = None, 0.2
        for tid, st in self.states.items():
            if st.visible or now - st.last_seen > 1.0:
                continue
            d = math.hypot(fx - st.last_foot[0], fy - st.last_foot[1])
            if d < best_d:
                best, best_d = tid, d
        if best is None:
            return None
        st = self.states.pop(best)
        st.track_id = det.track_id
        return st

    def _looks_like_fall(self, st: PostureState, now: float) -> bool:
        """Upright recently, then lying, with the top of the box dropping by >= 25 % of the upright height."""
        upright = [(t, top, ht) for t, ly, top, ht in st.history if not ly and now - t <= self.fall_window + 1.0]
        if not upright:
            return False
        t_up, top_up, h_up = upright[-1]
        top_now = st.history[-1][2]
        return (now - t_up) <= self.fall_window + 0.5 and (top_now - top_up) >= self.drop_fraction * h_up


def build_fall_detector(cfg) -> FallDetector | None:
    c = cfg.care
    if not c.enabled:
        return None
    from ..security.zones import parse_zones
    try:
        rest = parse_zones(c.rest_zones) if c.rest_zones else []
    except ValueError as exc:
        log.error("Invalid care.rest_zones (%s) - ignoring", exc)
        rest = []
    model = None
    mp_model = cfg.path(c.fall_model_path)
    if c.use_learned_model and mp_model.is_file():
        try:
            from .fall_model import FallClassifier
            model = FallClassifier.load(mp_model)
            log.info("Learned fall classifier loaded (%s, threshold %.2f)", mp_model.name, model.threshold)
        except Exception as exc:
            log.warning("Fall model unusable (%s) - using the rule", exc)
    pose = None
    mp = cfg.path(c.pose_model_path)
    if mp.is_file():
        try:
            pose = PoseEstimator(mp, threads=max(1, cfg.detector.threads // 2))
        except Exception as exc:
            log.warning("Pose model unavailable (%s) - using box-shape posture only", exc)
    else:
        log.info("No pose model at %s - fall detection uses box shape (run download-model)", mp)
    return FallDetector(pose, lying_angle=c.lying_angle, fall_window_seconds=c.fall_window_seconds,
                        model=model, rest_zones=rest)
