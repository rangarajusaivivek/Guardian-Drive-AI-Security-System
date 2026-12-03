"""Motor drivers.

`GpioMotors` drives an L298N / TB6612FNG dual H-bridge from the Pi's GPIO using
gpiozero, so speed is variable (the original project only had on/off).
Verified with the HIL simulation (guardian_drive/hil.py): gpiozero 2.x puts the
PWM duty cycle on the direction pin (IN1/IN2, IN3/IN4) and holds the enable pin
(ENA/ENB) HIGH while the motor exists. Both H-bridges accept PWM on the IN pins.

`SimMotors` is a stand-in for development without hardware. It integrates a
simple differential-drive model so the simulated camera can pan as the robot
turns.
"""
from __future__ import annotations

import logging
import math
import threading
import time
from typing import Protocol

log = logging.getLogger(__name__)


def _clamp(v: float, lo: float = -1.0, hi: float = 1.0) -> float:
    if not math.isfinite(v):
        return 0.0
    return max(lo, min(hi, v))


class Motors(Protocol):
    def set(self, left: float, right: float) -> None: ...
    def stop(self) -> None: ...
    def close(self) -> None: ...
    @property
    def state(self) -> tuple[float, float]: ...


class SimMotors:
    """Simulated differential drive. Tracks heading (degrees) and odometry."""

    TURN_RATE_DEG = 120.0   # deg/s at full differential
    SPEED_M_S = 0.5         # m/s at full speed

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._left = 0.0
        self._right = 0.0
        self.heading = 0.0
        self.distance_m = 0.0
        self._last = time.monotonic()

    def _integrate(self) -> None:
        now = time.monotonic()
        dt = now - self._last
        self._last = now
        self.heading = (self.heading + (self._left - self._right) / 2 * self.TURN_RATE_DEG * dt) % 360
        self.distance_m += abs(self._left + self._right) / 2 * self.SPEED_M_S * dt

    def set(self, left: float, right: float) -> None:
        with self._lock:
            self._integrate()
            self._left, self._right = _clamp(left), _clamp(right)

    def stop(self) -> None:
        self.set(0.0, 0.0)

    def pose(self) -> tuple[float, float]:
        with self._lock:
            self._integrate()
            return self.heading, self.distance_m

    @property
    def state(self) -> tuple[float, float]:
        return self._left, self._right

    def close(self) -> None:
        self.stop()


class GpioMotors:
    """Real motors through gpiozero. Imported lazily so non-Pi machines work."""

    def __init__(self, cfg) -> None:
        from gpiozero import Motor  # type: ignore

        self._left_motor = Motor(forward=cfg.left_forward, backward=cfg.left_backward,
                                 enable=cfg.left_enable, pwm=True)
        self._right_motor = Motor(forward=cfg.right_forward, backward=cfg.right_backward,
                                  enable=cfg.right_enable, pwm=True)
        self._left = 0.0
        self._right = 0.0
        self._lock = threading.Lock()
        log.info("GPIO motors ready (L: %s/%s/%s, R: %s/%s/%s)",
                 cfg.left_forward, cfg.left_backward, cfg.left_enable,
                 cfg.right_forward, cfg.right_backward, cfg.right_enable)

    @staticmethod
    def _apply(motor, value: float) -> None:
        if value > 0:
            motor.forward(value)
        elif value < 0:
            motor.backward(-value)
        else:
            motor.stop()

    def set(self, left: float, right: float) -> None:
        left, right = _clamp(left), _clamp(right)
        with self._lock:
            self._apply(self._left_motor, left)
            self._apply(self._right_motor, right)
            self._left, self._right = left, right

    def stop(self) -> None:
        self.set(0.0, 0.0)

    @property
    def state(self) -> tuple[float, float]:
        return self._left, self._right

    def close(self) -> None:
        try:
            self.stop()
        finally:
            self._left_motor.close()
            self._right_motor.close()
