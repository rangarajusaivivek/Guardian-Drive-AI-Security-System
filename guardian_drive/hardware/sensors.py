"""Distance sensor (HC-SR04 ultrasonic) for obstacle stop."""
from __future__ import annotations

import logging
import math

log = logging.getLogger(__name__)


class SimDistance:
    """Simulated sensor: nothing in the way unless a test sets `distance_cm`."""

    def __init__(self) -> None:
        self.distance_cm: float = 200.0

    def read_cm(self) -> float:
        return self.distance_cm

    def close(self) -> None:
        pass


class UltrasonicDistance:
    """HC-SR04 via gpiozero. ECHO must go through a 5V->3.3V divider (see docs/HARDWARE.md)."""

    def __init__(self, trigger: int, echo: int, max_distance_m: float = 2.0) -> None:
        from gpiozero import DistanceSensor  # type: ignore

        # Light smoothing (median of 5) with partial=True: responsive enough to stop
        # in time, still rejects single bad echoes. gpiozero's default (9) lagged.
        self._sensor = DistanceSensor(echo=echo, trigger=trigger, max_distance=max_distance_m,
                                      queue_len=5, partial=True)
        log.info("Ultrasonic sensor ready (trig=%s echo=%s)", trigger, echo)

    def read_cm(self) -> float:
        d = self._sensor.distance
        # HC-SR04 minimum range is 2 cm; 0 means "no echo yet" (e.g. at start-up),
        # which must not read as an obstacle touching the bumper.
        if d is None or d <= 0.02:
            return math.inf
        return d * 100.0

    def close(self) -> None:
        self._sensor.close()
