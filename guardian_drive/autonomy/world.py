"""A 2-D simulated home for developing autonomy without hardware (v3).

The world is an occupancy grid (0.05 m cells) built from walls and furniture. A differential-drive
robot moves in it according to the commanded wheel speeds (the same `motors.state` the real GPIO
driver gets), with wall collisions. It provides what the robot's sensors would report:

  * a 360-degree lidar scan (ray-cast, with noise),
  * wheel odometry (with slip/drift noise, so localisation has something to fix),
  * contact with the charging dock, battery level, an IMU (for lift / tilt tests),
  * "cliffs" (a staircase area) for the cliff sensors.

Coordinates: metres, x right, y up, theta in radians counter-clockwise from +x.
"""
from __future__ import annotations

import math
import random
import threading
import time
from dataclasses import dataclass

import numpy as np

RES = 0.05            # m per grid cell
WHEEL_BASE = 0.15     # m between wheels
VMAX = 0.5            # m/s at full wheel speed
ROBOT_RADIUS = 0.12   # m


@dataclass
class Pose:
    x: float
    y: float
    theta: float

    def as_tuple(self) -> tuple[float, float, float]:
        return self.x, self.y, self.theta


@dataclass
class Place:
    name: str
    x: float
    y: float
    theta: float = 0.0


# A small flat: living room, kitchen, hallway, bedroom. Walls are (x1, y1, x2, y2) in metres.
DEFAULT_WALLS = [
    (0, 0, 8, 0), (8, 0, 8, 6), (8, 6, 0, 6), (0, 6, 0, 0),          # outer
    (4.5, 0, 4.5, 2.2), (4.5, 3.2, 4.5, 6),                           # living | kitchen/bedroom (door 2.2-3.2)
    (4.5, 3.6, 6.0, 3.6), (7.0, 3.6, 8, 3.6),                          # kitchen | bedroom (door 6.0-7.0)
]
DEFAULT_FURNITURE = [  # (x1, y1, x2, y2) solid rectangles
    (0.4, 4.6, 2.4, 5.6),    # sofa
    (2.6, 2.4, 3.6, 3.2),    # coffee table
    (5.0, 0.3, 7.7, 0.9),    # kitchen counter
    (6.2, 4.4, 7.8, 5.8),    # bed
]
DEFAULT_PLACES = [
    Place("dock_approach", 0.6, 0.95, -math.pi / 2), Place("living_room", 2.0, 1.8), Place("front_door", 0.6, 3.0, math.pi),
    Place("kitchen", 6.0, 1.8), Place("bedroom", 5.4, 4.8), Place("hallway", 4.5, 2.7),
]
DOCK = (0.6, 0.15, math.pi / 2)   # dock face position (x, y) and the heading a docked robot faces


class SimWorld:
    def __init__(self, motors, walls=None, furniture=None, places=None, size=(8.0, 6.0), seed: int = 1,
                 start: Pose | None = None, battery_pct: float = 80.0, drain_scale: float = 1.0) -> None:
        self.motors = motors
        self.size = size
        self.walls = walls or DEFAULT_WALLS
        self.furniture = furniture or DEFAULT_FURNITURE
        self.places = {p.name: p for p in (places or DEFAULT_PLACES)}
        self.rng = random.Random(seed)
        self.grid = self._rasterise()
        self.pose = start or Pose(0.6, 0.6, math.pi / 2)
        self.odom = Pose(*self.pose.as_tuple())          # what wheel encoders would integrate
        self.battery_pct = battery_pct
        self.drain_scale = drain_scale
        self.docked = False
        self.bumped = False
        self.lifted = False                              # test hook: someone picks the robot up
        self.tilt_deg = 0.0
        self.dynamic_obstacles: list[tuple[float, float, float]] = []  # test hook: a box / a pet
        self.collisions = 0   # physics ticks spent pushing against something
        self.cliff_zone = (7.3, 2.0, 8.0, 3.0)           # stairs going down (x1, y1, x2, y2)
        self.distance_m = 0.0
        self._lock = threading.Lock()
        self._running = False
        self._last = time.monotonic()

    # ------------------------------------------------------------------ map
    def _rasterise(self) -> np.ndarray:
        w, h = int(self.size[0] / RES) + 1, int(self.size[1] / RES) + 1
        g = np.zeros((h, w), np.uint8)
        for x1, y1, x2, y2 in self.walls:
            n = int(max(abs(x2 - x1), abs(y2 - y1)) / (RES / 2)) + 1
            for k in range(n + 1):
                x, y = x1 + (x2 - x1) * k / n, y1 + (y2 - y1) * k / n
                g[min(h - 1, int(y / RES)), min(w - 1, int(x / RES))] = 1
        for x1, y1, x2, y2 in self.furniture:
            g[int(y1 / RES):int(y2 / RES) + 1, int(x1 / RES):int(x2 / RES) + 1] = 1
        return g

    def occupied(self, x: float, y: float) -> bool:
        i, j = int(y / RES), int(x / RES)
        if i < 0 or j < 0 or i >= self.grid.shape[0] or j >= self.grid.shape[1]:
            return True
        return bool(self.grid[i, j])

    def collides(self, x: float, y: float) -> bool:
        if any(math.hypot(x - ox, y - oy) < orad + ROBOT_RADIUS for ox, oy, orad in self.dynamic_obstacles):
            return True
        for a in np.linspace(0, 2 * math.pi, 12, endpoint=False):
            if self.occupied(x + ROBOT_RADIUS * math.cos(a), y + ROBOT_RADIUS * math.sin(a)):
                return True
        return False

    # ------------------------------------------------------------------ physics
    def step(self, dt: float) -> None:
        l, r = self.motors.state
        v = (l + r) / 2 * VMAX
        w = (r - l) * VMAX / WHEEL_BASE
        with self._lock:
            if self.lifted:
                v = w = 0.0  # wheels spin in the air
            p = self.pose
            nth = p.theta + w * dt
            nx = p.x + v * math.cos(p.theta + w * dt / 2) * dt
            ny = p.y + v * math.sin(p.theta + w * dt / 2) * dt
            self.bumped = False
            if self.collides(nx, ny):
                nx, ny = p.x, p.y
                self.bumped = abs(v) > 1e-3
                self.collisions += int(self.bumped)
            moved = math.hypot(nx - p.x, ny - p.y)
            self.distance_m += moved
            self.pose = Pose(nx, ny, (nth + math.pi) % (2 * math.pi) - math.pi)
            # wheel odometry: same motion, with slip / scale error (what encoders would report)
            if moved > 0 or abs(w) > 1e-6:
                o = self.odom
                slip = 1.0 + self.rng.gauss(0, 0.03)
                dth = w * dt * (1.0 + self.rng.gauss(0, 0.04)) + 0.002 * v * dt  # small systematic drift
                self.odom = Pose(o.x + moved * slip * math.cos(o.theta + dth / 2) * (1 if v >= 0 else -1),
                                 o.y + moved * slip * math.sin(o.theta + dth / 2) * (1 if v >= 0 else -1),
                                 (o.theta + dth + math.pi) % (2 * math.pi) - math.pi)
            # dock contact: within 7 cm of the dock face, facing it
            dx, dy = self.pose.x - DOCK[0], self.pose.y - DOCK[1] - ROBOT_RADIUS
            facing = abs(((self.pose.theta - (DOCK[2] + math.pi)) + math.pi) % (2 * math.pi) - math.pi) < 0.35
            self.docked = math.hypot(dx, dy) < 0.07 and facing
            # battery: drains with motion and idle electronics; charges on the dock
            if self.docked:
                self.battery_pct = min(100.0, self.battery_pct + 2.0 * dt * self.drain_scale)
            else:
                drain = (0.004 + 0.02 * (abs(l) + abs(r)) / 2) * dt * self.drain_scale
                self.battery_pct = max(0.0, self.battery_pct - drain)

    def start(self) -> "SimWorld":
        self._running = True
        threading.Thread(target=self._loop, name="sim-world", daemon=True).start()
        return self

    def _loop(self) -> None:
        self._last = time.monotonic()
        while self._running:
            now = time.monotonic()
            self.step(min(0.1, now - self._last))
            self._last = now
            time.sleep(0.02)

    def stop(self) -> None:
        self._running = False

    # ------------------------------------------------------------------ sensors
    def lidar(self, n: int = 180, max_range: float = 6.0, noise: float = 0.01,
              obstacles: list[tuple[float, float, float]] | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(angles relative to the robot, ranges in m). inf where nothing is hit. obstacles: (x, y, r) discs."""
        with self._lock:
            p = self.pose
        angles = np.linspace(-math.pi, math.pi, n, endpoint=False)
        steps = np.arange(0.05, max_range, RES / 2)
        gx = p.x + np.cos(p.theta + angles)[:, None] * steps[None, :]
        gy = p.y + np.sin(p.theta + angles)[:, None] * steps[None, :]
        ii = np.clip((gy / RES).astype(int), 0, self.grid.shape[0] - 1)
        jj = np.clip((gx / RES).astype(int), 0, self.grid.shape[1] - 1)
        hit = self.grid[ii, jj].astype(bool)
        obstacles = list(obstacles or []) + list(self.dynamic_obstacles)
        if obstacles:
            for ox, oy, orad in obstacles:
                hit |= (gx - ox) ** 2 + (gy - oy) ** 2 <= orad ** 2
        first = np.where(hit.any(axis=1), hit.argmax(axis=1), -1)
        ranges = np.where(first >= 0, steps[np.maximum(first, 0)], np.inf)
        ranges = ranges + np.where(np.isfinite(ranges), np.array([self.rng.gauss(0, noise) for _ in range(n)]), 0)
        return angles, ranges

    def toggle_obstacle(self, ahead_m: float = 0.45, radius: float = 0.12) -> bool:
        """Drop (or remove) a small obstacle in front of the robot. Returns True if one was added."""
        if self.dynamic_obstacles:
            self.dynamic_obstacles.clear()
            return False
        with self._lock:
            p = self.pose
        self.dynamic_obstacles.append((p.x + ahead_m * math.cos(p.theta), p.y + ahead_m * math.sin(p.theta), radius))
        return True

    def imu(self) -> tuple[float, float, float]:
        """Accelerometer in g (x, y, z). Flat and still: (0, 0, 1)."""
        z = 1.0 + (self.rng.gauss(0.35, 0.05) if self.lifted else self.rng.gauss(0, 0.01))
        t = math.radians(self.tilt_deg)
        return math.sin(t), 0.0, z * math.cos(t)

    def over_cliff(self, forward: bool = True) -> bool:
        with self._lock:
            p = self.pose
        d = 0.16 if forward else -0.16
        x, y = p.x + d * math.cos(p.theta), p.y + d * math.sin(p.theta)
        x1, y1, x2, y2 = self.cliff_zone
        return x1 <= x <= x2 and y1 <= y <= y2

    def compass_heading_deg(self) -> float:
        """Heading for the synthetic camera's panorama (clockwise degrees)."""
        return (-math.degrees(self.pose.theta) + 90) % 360

    def dock_in_view(self, fov_deg: float = 62.0) -> tuple[float, float] | None:
        """(bearing in rad, positive = left; distance in m) to the dock tag if the camera can see it."""
        p = self.pose
        tx, ty = DOCK[0], DOCK[1]
        dx, dy = tx - p.x, ty - p.y
        dist = math.hypot(dx, dy)
        bearing = (math.atan2(dy, dx) - p.theta + math.pi) % (2 * math.pi) - math.pi
        if abs(bearing) > math.radians(fov_deg / 2) or dist > 4.0 or dist < 0.05:
            return None
        return bearing, dist
