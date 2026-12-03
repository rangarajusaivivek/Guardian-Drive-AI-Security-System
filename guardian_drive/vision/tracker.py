"""Multi-object tracker.

Gives each detected object a stable ID across frames, so the threat engine can
reason about *behaviour over time* (loitering, dwell time, speed) instead of
single frames. Greedy IoU matching with a centre-distance fallback - cheap
enough for a Pi and good enough at 5-15 detection fps.
"""
from __future__ import annotations

import itertools
import math
import time
from collections import deque
from dataclasses import dataclass, field

from .detector import Detection


def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-9)


@dataclass
class Track:
    id: int
    label: str
    box: tuple[float, float, float, float]
    score: float
    first_seen: float
    last_seen: float
    hits: int = 1
    misses: int = 0
    history: deque = field(default_factory=lambda: deque(maxlen=60))
    zones: set[str] = field(default_factory=set)

    @property
    def age(self) -> float:
        return self.last_seen - self.first_seen

    @property
    def center(self) -> tuple[float, float]:
        return (self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2

    def speed(self) -> float:
        """Average speed in frame-widths per second over the recent history."""
        if len(self.history) < 2:
            return 0.0
        (t0, x0, y0), (t1, x1, y1) = self.history[0], self.history[-1]
        dt = t1 - t0
        return math.hypot(x1 - x0, y1 - y0) / dt if dt > 0 else 0.0


class Tracker:
    def __init__(self, iou_threshold: float = 0.2, max_center_dist: float = 0.15,
                 max_misses: int = 15, min_hits: int = 2, new_track_confidence: float = 0.0) -> None:
        self.iou_threshold = iou_threshold
        self.max_center_dist = max_center_dist
        self.max_misses = max_misses
        self.min_hits = min_hits
        # Detections below this score can extend a track but not create one.
        self.new_track_confidence = new_track_confidence
        self.tracks: dict[int, Track] = {}
        self._ids = itertools.count(1)
        self.total_created = 0

    def reset(self) -> None:
        self.tracks.clear()

    def update(self, detections: list[Detection], now: float | None = None) -> list[Track]:
        """Match detections to tracks; sets `track_id` on each detection.

        Returns confirmed tracks (seen in >= min_hits frames) that were updated now.
        """
        now = time.time() if now is None else now
        pairs = []
        for tid, tr in self.tracks.items():
            for di, det in enumerate(detections):
                if det.label != tr.label:
                    continue
                score = iou(tr.box, det.box)
                if score < self.iou_threshold:
                    cx, cy = det.center
                    tx, ty = tr.center
                    dist = math.hypot(cx - tx, cy - ty)
                    if det.label == "person":
                        # A falling person's box changes shape completely, but their feet stay put:
                        # compare bottom-centre points too, so a fall doesn't spawn a new identity.
                        fx, fy = det.foot
                        gx, gy = (tr.box[0] + tr.box[2]) / 2, tr.box[3]
                        dist = min(dist, math.hypot(fx - gx, fy - gy))
                    if dist > self.max_center_dist:
                        continue
                    score = 0.01 * (1 - dist / self.max_center_dist)  # weaker than any IoU match
                pairs.append((score, tid, di))
        pairs.sort(reverse=True)
        used_tracks, used_dets = set(), set()
        for score, tid, di in pairs:
            if tid in used_tracks or di in used_dets:
                continue
            used_tracks.add(tid)
            used_dets.add(di)
            tr, det = self.tracks[tid], detections[di]
            tr.box, tr.score, tr.last_seen = det.box, det.score, now
            tr.hits += 1
            tr.misses = 0
            tr.history.append((now, *det.center))
            det.track_id = tid

        for di, det in enumerate(detections):
            if di in used_dets:
                continue
            if det.score < self.new_track_confidence:
                continue  # too weak to start a track; left without a track_id
            tid = next(self._ids)
            self.total_created += 1
            tr = Track(tid, det.label, det.box, det.score, now, now)
            tr.history.append((now, *det.center))
            self.tracks[tid] = tr
            det.track_id = tid

        for tid in list(self.tracks):
            if tid not in used_tracks and self.tracks[tid].last_seen != now:
                self.tracks[tid].misses += 1
                if self.tracks[tid].misses > self.max_misses:
                    del self.tracks[tid]

        return [t for t in self.tracks.values() if t.last_seen == now and t.hits >= self.min_hits]

    def confirmed(self) -> list[Track]:
        return [t for t in self.tracks.values() if t.hits >= self.min_hits]
