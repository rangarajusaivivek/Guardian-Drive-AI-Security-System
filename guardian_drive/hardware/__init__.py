"""Hardware abstraction: every device has a real (Pi) and a simulated implementation."""
from __future__ import annotations

import logging

from .camera import Camera, OpenCVCamera, Picamera2Camera, SyntheticCamera, open_camera
from .motors import GpioMotors, SimMotors
from .sensors import SimDistance, UltrasonicDistance

log = logging.getLogger(__name__)


def open_motors(cfg, real_hardware: bool):
    if real_hardware:
        try:
            return GpioMotors(cfg.drive)
        except Exception as exc:
            log.error("GPIO motors unavailable (%s) - falling back to simulated motors", exc)
    return SimMotors()


def open_distance(cfg, real_hardware: bool):
    if real_hardware:
        try:
            return UltrasonicDistance(cfg.drive.ultrasonic_trigger, cfg.drive.ultrasonic_echo)
        except Exception as exc:
            log.error("Ultrasonic sensor unavailable (%s) - obstacle stop disabled", exc)
    return SimDistance()


__all__ = [
    "Camera", "OpenCVCamera", "Picamera2Camera", "SyntheticCamera", "open_camera",
    "GpioMotors", "SimMotors", "SimDistance", "UltrasonicDistance",
    "open_motors", "open_distance",
]
