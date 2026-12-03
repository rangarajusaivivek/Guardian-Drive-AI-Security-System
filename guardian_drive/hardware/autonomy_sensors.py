"""v3 sensors: battery, IMU, cliff sensors, lidar, wheel odometry - real drivers and simulator twins.

Real parts (see docs/HARDWARE.md):
  * Battery: INA219 current/voltage monitor on I2C (0x40) in the battery line; 2S Li-ion.
  * IMU: MPU-6050 on I2C (0x68) - lift, tip-over and impact detection.
  * Cliff: 2x TCRT5000 IR reflectance modules (front, rear) on GPIO - digital "no floor" output.
  * Lidar: Slamtec RPLIDAR A1/C1 on USB serial (needs `pip install rplidar-roboticia`).
  * Odometry: hall-effect wheel encoders on GPIO (gpiozero RotaryEncoder).
The real drivers are written to the parts' datasheets and libraries but have not been run on
hardware yet; the simulator twins are what the tests exercise.
"""
from __future__ import annotations

import logging
import math
import threading
import time

import numpy as np

log = logging.getLogger(__name__)

# 2S Li-ion open-circuit voltage -> state of charge (approximate)
LIION_2S_CURVE = [(6.0, 0), (6.6, 5), (7.0, 15), (7.2, 30), (7.4, 50), (7.6, 65), (7.8, 80), (8.0, 90), (8.4, 100)]


def voltage_to_percent(v: float) -> float:
    pts = LIION_2S_CURVE
    if v <= pts[0][0]:
        return 0.0
    for (v1, p1), (v2, p2) in zip(pts, pts[1:]):
        if v <= v2:
            return p1 + (p2 - p1) * (v - v1) / (v2 - v1)
    return 100.0


# ----------------------------------------------------------------------------- battery
class SimBattery:
    def __init__(self, world) -> None:
        self.world = world

    @property
    def percent(self) -> float:
        return self.world.battery_pct

    @property
    def charging(self) -> bool:
        return self.world.docked


class INA219Battery:
    def __init__(self, bus: int = 1, address: int = 0x40, shunt_ohms: float = 0.1) -> None:
        from smbus2 import SMBus  # type: ignore
        self.bus = SMBus(bus)
        self.addr, self.shunt = address, shunt_ohms
        self.bus.write_i2c_block_data(self.addr, 0x00, [0x39, 0x9F])  # 32V range, 320mV shunt, continuous

    def _read(self, reg: int) -> int:
        hi, lo = self.bus.read_i2c_block_data(self.addr, reg, 2)
        return (hi << 8) | lo

    @property
    def voltage(self) -> float:
        return (self._read(0x02) >> 3) * 0.004

    @property
    def current_a(self) -> float:
        raw = self._read(0x01)
        raw = raw - 65536 if raw > 32767 else raw
        return raw * 1e-5 / self.shunt

    @property
    def percent(self) -> float:
        return voltage_to_percent(self.voltage)

    @property
    def charging(self) -> bool:
        return self.current_a < -0.05  # current flows into the battery


# ----------------------------------------------------------------------------- IMU
class MPU6050:
    def __init__(self, bus: int = 1, address: int = 0x68) -> None:
        from smbus2 import SMBus  # type: ignore
        self.bus, self.addr = SMBus(bus), address
        self.bus.write_byte_data(self.addr, 0x6B, 0)  # wake up

    def accel_g(self) -> tuple[float, float, float]:
        d = self.bus.read_i2c_block_data(self.addr, 0x3B, 6)
        vals = [((d[i] << 8) | d[i + 1]) for i in (0, 2, 4)]
        return tuple((v - 65536 if v > 32767 else v) / 16384.0 for v in vals)  # +-2g range


class SimIMU:
    def __init__(self, world) -> None:
        self.world = world

    def accel_g(self) -> tuple[float, float, float]:
        return self.world.imu()


class MotionGuard:
    """Detects being lifted (theft), tipped over, or hit, from the accelerometer.

    lifted : |a| departs from 1 g upward / free-fall-ish for >0.3 s while the robot isn't driving
    tipped : tilt > 40 degrees for >0.5 s
    impact : a spike > 2.2 g
    """

    def __init__(self, imu, drive=None) -> None:
        self.imu = imu
        self.drive = drive
        self.lifted = self.tipped = False
        self.impacts = 0
        self._lift_since = self._tilt_since = None
        self.events: list[tuple[float, str]] = []
        self._running = False

    def update(self, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        ax, ay, az = self.imu.accel_g()
        mag = math.sqrt(ax * ax + ay * ay + az * az)
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, az / max(1e-6, mag)))))
        if mag > 2.2:
            self.impacts += 1
            self.events.append((time.time(), "impact"))
        lifting = abs(mag - 1.0) > 0.22
        self._lift_since = (self._lift_since or now) if lifting else None
        was = self.lifted
        self.lifted = self._lift_since is not None and now - self._lift_since > 0.3
        if self.lifted and not was:
            self.events.append((time.time(), "lifted"))
        self._tilt_since = (self._tilt_since or now) if tilt > 40 else None
        was_t = self.tipped
        self.tipped = self._tilt_since is not None and now - self._tilt_since > 0.5
        if self.tipped and not was_t:
            self.events.append((time.time(), "tipped"))
            if self.drive is not None:
                self.drive.stop()
        self.events = self.events[-20:]

    def start(self) -> "MotionGuard":
        self._running = True

        def loop():
            while self._running:
                try:
                    self.update()
                except Exception:
                    log.exception("IMU read failed")
                    time.sleep(1)
                time.sleep(0.05)
        threading.Thread(target=loop, name="imu", daemon=True).start()
        return self

    def stop(self) -> None:
        self._running = False


# ----------------------------------------------------------------------------- cliff sensors
class GpioCliff:
    def __init__(self, front_pin: int, rear_pin: int) -> None:
        from gpiozero import DigitalInputDevice  # type: ignore
        # TCRT5000 module (LM393 open-collector): output HIGH when nothing reflects (no floor).
        # Internal pull-up: a loose wire also reads HIGH, i.e. "cliff" - fail safe.
        self.front = DigitalInputDevice(front_pin, pull_up=True) if front_pin else None
        self.rear = DigitalInputDevice(rear_pin, pull_up=True) if rear_pin else None

    def state(self) -> tuple[bool, bool]:
        return (bool(self.front.value) if self.front else False,
                bool(self.rear.value) if self.rear else False)


class SimCliff:
    def __init__(self, world) -> None:
        self.world = world

    def state(self) -> tuple[bool, bool]:
        return self.world.over_cliff(True), self.world.over_cliff(False)


# ----------------------------------------------------------------------------- lidar & odometry
class SimLidar:
    def __init__(self, world, beams: int = 180) -> None:
        self.world, self.beams = world, beams
        self.dynamic_obstacles: list[tuple[float, float, float]] = []

    def scan(self) -> tuple[np.ndarray, np.ndarray]:
        return self.world.lidar(self.beams, obstacles=self.dynamic_obstacles)


class RPLidar:
    """Slamtec RPLIDAR via `rplidar-roboticia`. Keeps the latest full revolution."""

    def __init__(self, port: str = "/dev/ttyUSB0") -> None:
        from rplidar import RPLidar as _RP  # type: ignore
        self._dev = _RP(port)
        self._latest: tuple[np.ndarray, np.ndarray] | None = None
        threading.Thread(target=self._loop, name="rplidar", daemon=True).start()

    def _loop(self) -> None:
        for scan in self._dev.iter_scans(max_buf_meas=3000):
            a = np.radians([-m[1] for m in scan])          # device angles are clockwise
            r = np.array([m[2] / 1000.0 for m in scan])    # mm -> m
            a = (a + np.pi) % (2 * np.pi) - np.pi
            self._latest = (a, r)

    def scan(self) -> tuple[np.ndarray, np.ndarray] | None:
        return self._latest


class SimOdometry:
    def __init__(self, world) -> None:
        self.world = world

    def pose(self) -> tuple[float, float, float]:
        return self.world.odom.as_tuple()


class EncoderOdometry:
    """Wheel encoders (gpiozero RotaryEncoder) -> dead-reckoned pose."""

    def __init__(self, left_a: int, left_b: int, right_a: int, right_b: int, ticks_per_m: float = 2000.0,
                 wheel_base: float = 0.15) -> None:
        from gpiozero import RotaryEncoder  # type: ignore
        self.le = RotaryEncoder(left_a, left_b, max_steps=0)
        self.re = RotaryEncoder(right_a, right_b, max_steps=0)
        self.tpm, self.b = ticks_per_m, wheel_base
        self._x = self._y = self._th = 0.0
        self._last = (0, 0)

    def pose(self) -> tuple[float, float, float]:
        l, r = self.le.steps, self.re.steps
        dl, dr = (l - self._last[0]) / self.tpm, (r - self._last[1]) / self.tpm
        self._last = (l, r)
        d, dth = (dl + dr) / 2, (dr - dl) / self.b
        self._x += d * math.cos(self._th + dth / 2)
        self._y += d * math.sin(self._th + dth / 2)
        self._th = (self._th + dth + math.pi) % (2 * math.pi) - math.pi
        return self._x, self._y, self._th


class WorldDistance:
    """Simulated ultrasonic: the forward lidar beam."""

    def __init__(self, world) -> None:
        self.world = world

    def read_cm(self) -> float:
        a, r = self.world.lidar(36, noise=0.0)
        front = r[np.abs(a) < 0.15]
        v = float(front.min()) if len(front) else math.inf
        return v * 100 if math.isfinite(v) else math.inf

    def close(self) -> None:
        pass
