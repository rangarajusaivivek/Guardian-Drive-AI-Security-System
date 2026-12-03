"""Hardware-in-the-loop: the real GPIO driver code on gpiozero's simulated pins."""
import time

import pytest

pytest.importorskip("gpiozero")

from guardian_drive.drive import DriveController
from guardian_drive.hardware import GpioMotors, UltrasonicDistance
from guardian_drive.hil import ECHO_TIMING_RELIABLE, MockHardware

needs_echo_timing = pytest.mark.skipif(
    not ECHO_TIMING_RELIABLE,
    reason="gpiozero's mock HC-SR04 needs sub-millisecond timers; Windows timers tick every ~15 ms")


@pytest.fixture
def hil(cfg):
    hw = MockHardware(cfg)
    motors = GpioMotors(cfg.drive)
    sensor = UltrasonicDistance(cfg.drive.ultrasonic_trigger, cfg.drive.ultrasonic_echo)
    cfg.drive.watchdog_ms = 300
    drive = DriveController(motors, sensor, cfg.drive)
    yield hw, drive
    drive.close()
    sensor.close()
    motors.close()
    hw.close()


def test_forward_drives_pwm_on_direction_pins(hil):
    hw, drive = hil
    drive.command(0.5, 0.5)
    p = hw.motor_pins()
    cap = drive.cfg.max_speed
    assert p["left_fwd"] == pytest.approx(0.5 * cap) and p["left_back"] == 0
    assert p["right_fwd"] == pytest.approx(0.5 * cap) and p["right_back"] == 0
    assert p["left_en"] == 1 and p["right_en"] == 1


def test_reverse_and_spin_polarity(hil):
    hw, drive = hil
    drive.command(-1, -1)
    l, r = hw.wheel_outputs()
    assert l < 0 and r < 0
    drive.command(-0.7, 0.7)
    l, r = hw.wheel_outputs()
    assert l < 0 < r


def test_watchdog_releases_pins(hil):
    hw, drive = hil
    drive.command(1, 1)
    t0 = time.monotonic()
    while hw.wheel_outputs() != (0.0, 0.0) and time.monotonic() - t0 < 2:
        time.sleep(0.005)
    elapsed = time.monotonic() - t0
    assert hw.wheel_outputs() == (0.0, 0.0)
    assert 0.28 <= elapsed <= 0.36  # watchdog 300 ms + one 20 ms tick (+ scheduling slack)


@needs_echo_timing
def test_emulated_ultrasonic_reads_distance(hil):
    hw, drive = hil
    hw.set_distance_cm(60)
    time.sleep(0.5)
    assert drive.sensor.read_cm() == pytest.approx(60, abs=8)


@needs_echo_timing
def test_obstacle_blocks_forward_on_the_pins(hil):
    hw, drive = hil
    hw.set_distance_cm(12)
    time.sleep(0.5)
    drive.command(1, 1)
    l, r = hw.wheel_outputs()
    assert l + r == pytest.approx(0, abs=1e-6)
    drive.command(-1, -1)  # backing away is allowed
    l, r = hw.wheel_outputs()
    assert l < 0 and r < 0


def test_estop_zeroes_pins(hil):
    hw, drive = hil
    drive.command(1, 1)
    drive.emergency_stop()
    assert hw.wheel_outputs() == (0.0, 0.0)
    drive.command(1, 1)
    assert hw.wheel_outputs() == (0.0, 0.0)


def test_direct_distance_fallback_blocks_forward(cfg):
    """The Windows fallback (HilDistance) still exercises the real motor code on simulated pins."""
    from guardian_drive.hil import HilDistance
    hw = MockHardware(cfg)
    motors = GpioMotors(cfg.drive)
    drive = DriveController(motors, HilDistance(hw), cfg.drive)
    try:
        hw.set_distance_cm(12)
        time.sleep(0.15)
        drive.command(1, 1)
        l, r = hw.wheel_outputs()
        assert l + r == pytest.approx(0, abs=1e-6)
    finally:
        drive.close()
        motors.close()
        hw.close()
