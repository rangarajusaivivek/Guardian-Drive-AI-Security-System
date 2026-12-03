import time

import pytest

from guardian_drive.drive import DriveController
from guardian_drive.hardware import SimDistance, SimMotors


@pytest.fixture
def drive(cfg):
    cfg.drive.watchdog_ms = 200
    d = DriveController(SimMotors(), SimDistance(), cfg.drive)
    yield d
    d.close()


def test_speed_is_capped_server_side(drive):
    left, right = drive.command(5.0, -5.0)  # malicious / buggy client
    assert left == pytest.approx(drive.cfg.max_speed)
    assert right == pytest.approx(-drive.cfg.max_speed)


def test_nan_is_rejected(drive):
    assert drive.command(float("nan"), 0.5)[0] == 0.0


def test_watchdog_stops_motors_when_commands_stop(drive):
    drive.command(1, 1)
    assert drive.motors.state != (0.0, 0.0)
    time.sleep(0.45)
    assert drive.motors.state == (0.0, 0.0)
    assert drive.watchdog_stops == 1


def test_heartbeat_keeps_motion_alive(drive):
    drive.command(0.5, 0.5)
    for _ in range(6):
        time.sleep(0.08)
        drive.heartbeat()
    assert drive.motors.state != (0.0, 0.0)


def test_obstacle_blocks_forward_but_allows_turning(drive):
    drive.sensor.distance_cm = 10
    time.sleep(0.12)  # let the watchdog loop sample the sensor
    left, right = drive.command(1, 1)
    assert left + right == pytest.approx(0)
    left, right = drive.command(-0.7, 0.7)  # spin away
    assert left < 0 < right
    left, right = drive.command(-1, -1)  # reverse away
    assert left < 0 and right < 0
    assert drive.blocked_commands >= 1


def test_emergency_stop_latches(drive):
    drive.emergency_stop()
    assert drive.command(1, 1) == (0.0, 0.0)
    assert not drive.start_patrol()
    drive.release_estop()
    assert drive.command(1, 1)[0] > 0


def test_patrol_runs_pauses_and_yields_to_manual_control(drive):
    drive.cfg.patrol_route = [["forward", 5]]
    assert drive.start_patrol()
    time.sleep(0.2)
    assert drive.motors.state[0] > 0
    drive.pause_patrol(0.5)
    time.sleep(0.15)
    assert drive.motors.state == (0.0, 0.0)
    drive.command(-0.3, 0.3)  # manual input cancels the patrol
    assert not drive.patrolling
