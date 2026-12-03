"""Hardware-in-the-loop (HIL) simulation.

Runs the *real* Raspberry Pi hardware code - `GpioMotors` (gpiozero Motor
with PWM) and `UltrasonicDistance` (gpiozero DistanceSensor) - against
gpiozero's mock pin factory instead of physical pins:

  * every motor command becomes PWM duty cycles on simulated BCM pins
    17/27/12 (left) and 23/24/13 (right), which can be read back and logged;
  * the HC-SR04 is emulated with a trigger pin that answers each pulse with an
    echo whose duration encodes a distance you choose.

This exercises the same code paths as the robot, minus the electrons, so
wiring logic, PWM polarity, the watchdog and the obstacle stop can be
verified on a laptop. Start it with:  guardian-drive run --hil
"""
from __future__ import annotations

import logging

log = logging.getLogger(__name__)

SPEED_OF_SOUND_CM_S = 34300.0


class MockHardware:
    def __init__(self, cfg) -> None:
        from gpiozero import Device
        from gpiozero.pins.mock import MockFactory, MockPWMPin, MockTriggerPin

        class PWMTriggerPin(MockTriggerPin, MockPWMPin):
            """HC-SR04 trigger pin compatible with a PWM-capable mock factory."""

        self.cfg = cfg
        self.factory = MockFactory(pin_class=MockPWMPin)
        Device.pin_factory = self.factory
        d = cfg.drive
        self.echo = self.factory.pin(d.ultrasonic_echo)
        self.trigger = self.factory.pin(d.ultrasonic_trigger, pin_class=PWMTriggerPin,
                                        echo_pin=self.echo, echo_time=self._echo_time(150))
        self.distance_cm = 150.0
        log.info("HIL: gpiozero mock pin factory installed (real GPIO driver code, simulated pins)")

    @staticmethod
    def _echo_time(cm: float) -> float:
        return 2 * cm / SPEED_OF_SOUND_CM_S

    def set_distance_cm(self, cm: float) -> None:
        self.distance_cm = float(cm)
        self.trigger.echo_time = self._echo_time(cm)

    def pin(self, bcm: int) -> float:
        """Current state of a BCM pin: 0/1 for digital, 0..1 duty cycle for PWM."""
        return float(self.factory.pin(bcm).state or 0.0)

    def motor_pins(self) -> dict[str, float]:
        d = self.cfg.drive
        return {
            "left_fwd": self.pin(d.left_forward), "left_back": self.pin(d.left_backward),
            "left_en": self.pin(d.left_enable),
            "right_fwd": self.pin(d.right_forward), "right_back": self.pin(d.right_backward),
            "right_en": self.pin(d.right_enable),
        }

    def wheel_outputs(self) -> tuple[float, float]:
        """Signed wheel drive as the H-bridge would see it: (fwd - back) * enable."""
        p = self.motor_pins()
        return ((p["left_fwd"] - p["left_back"]) * p["left_en"],
                (p["right_fwd"] - p["right_back"]) * p["right_en"])

    def close(self) -> None:
        try:
            self.factory.reset()
        except Exception:
            pass


class HilDistance:
    """Distance read straight from the emulation, for platforms whose timers can't emulate echoes.

    gpiozero's mock HC-SR04 answers each trigger with an echo a few milliseconds long. On Windows,
    timer granularity (~15 ms) makes those echoes unmeasurable, so `--hil` falls back to this.
    The motor side (PWM on simulated pins) is unaffected.
    """

    def __init__(self, hw: MockHardware) -> None:
        self.hw = hw

    def read_cm(self) -> float:
        return self.hw.distance_cm

    def close(self) -> None:
        pass


ECHO_TIMING_RELIABLE = __import__("sys").platform != "win32"
