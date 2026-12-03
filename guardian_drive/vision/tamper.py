"""Camera tamper detection.

An intruder's first move against a security camera is to cover it, blind it,
or knock it out of focus. This detector learns a rolling baseline of the
image's brightness and sharpness and flags sudden, sustained departures:

  * covered  - frame goes almost black / uniform (hand, tape, bag)
  * blinded  - frame saturates (flashlight pointed at the lens)
  * blurred  - sharpness collapses relative to baseline (smeared lens, defocus)

Baselines only update while the image looks healthy, and checks pause while
the robot is driving (motion blur is expected then).
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class TamperState:
    tampered: bool
    reason: str = ""
    brightness: float = 0.0
    sharpness: float = 0.0
    contrast: float = 0.0
    since: float = 0.0


class TamperDetector:
    def __init__(self, sustain_seconds: float = 2.0, warmup_frames: int = 30) -> None:
        self.sustain = sustain_seconds
        self.warmup = warmup_frames
        self._n = 0
        self._base_sharp = None
        self._suspect_since: float | None = None
        self._suspect_reason = ""
        self.state = TamperState(False)

    @staticmethod
    def measure(frame_bgr: np.ndarray) -> tuple[float, float, float]:
        gray = cv2.cvtColor(cv2.resize(frame_bgr, (160, 120)), cv2.COLOR_BGR2GRAY)
        brightness = float(gray.mean())
        contrast = float(gray.std())
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        return brightness, sharpness, contrast

    def update(self, frame_bgr: np.ndarray, moving: bool = False, now: float | None = None) -> TamperState:
        now = time.time() if now is None else now
        b, s, c = self.measure(frame_bgr)
        self._n += 1
        reason = ""
        if b < 18 and c < 10:
            reason = "covered"
        elif b > 235 and c < 15:
            reason = "blinded"
        elif (self._base_sharp and self._n > self.warmup and not moving
              and s < self._base_sharp * 0.12 and c < 25):
            reason = "blurred"

        if not reason:
            # Healthy frame: update baseline (slow EMA so a gradual change isn't learned instantly)
            if not moving:
                self._base_sharp = s if self._base_sharp is None else 0.97 * self._base_sharp + 0.03 * s
            self._suspect_since = None
            self.state = TamperState(False, "", b, s, c)
            return self.state

        if self._suspect_since is None or reason != self._suspect_reason:
            self._suspect_since, self._suspect_reason = now, reason
        tampered = now - self._suspect_since >= self.sustain
        self.state = TamperState(tampered, reason if tampered else "", b, s, c,
                                 self._suspect_since if tampered else 0.0)
        return self.state
