"""Localisation: wheel odometry corrected by lidar scan matching against the map (v3).

Odometry drifts (wheel slip, uneven floors). Every scan, the lidar points are aligned to the
occupied cells of the map with a few iterations of point-to-point ICP, starting from the odometry
guess. A sanity gate rejects corrections that are implausibly large or poorly supported, so a bad
match (open doors, people standing around) can't throw the robot off.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial import cKDTree

from .mapping import OccupancyGrid


class ScanMatcher:
    def __init__(self, grid: OccupancyGrid, max_iter: int = 15, max_pair_dist: float = 0.3) -> None:
        occ = np.argwhere(grid.occupied_mask())
        self.points = np.column_stack(((occ[:, 1] + 0.5) * grid.res, (occ[:, 0] + 0.5) * grid.res))
        self.tree = cKDTree(self.points) if len(self.points) else None
        self.max_iter = max_iter
        self.max_pair = max_pair_dist

    def match(self, pose: tuple[float, float, float], angles: np.ndarray, ranges: np.ndarray
              ) -> tuple[tuple[float, float, float], float]:
        """Returns (corrected pose, fraction of scan points that matched the map)."""
        if self.tree is None:
            return pose, 0.0
        ok = np.isfinite(ranges)
        a, r = angles[ok], ranges[ok]
        if len(r) < 20:
            return pose, 0.0
        local = np.column_stack((r * np.cos(a), r * np.sin(a)))
        x, y, th = pose
        inlier_frac = 0.0
        for _ in range(self.max_iter):
            c, s = math.cos(th), math.sin(th)
            world = local @ np.array([[c, s], [-s, c]]) + np.array([x, y])
            d, idx = self.tree.query(world)
            m = d < self.max_pair
            inlier_frac = float(m.mean())
            if m.sum() < 15:
                break
            src, dst = world[m], self.points[idx[m]]
            mu_s, mu_d = src.mean(0), dst.mean(0)
            H = (src - mu_s).T @ (dst - mu_d)
            U, _, Vt = np.linalg.svd(H)
            R = Vt.T @ U.T
            if np.linalg.det(R) < 0:
                Vt[1] *= -1
                R = Vt.T @ U.T
            dth = math.atan2(R[1, 0], R[0, 0])
            t = mu_d - R @ mu_s
            # apply the incremental transform to the pose
            nx = R[0, 0] * x + R[0, 1] * y + t[0]
            ny = R[1, 0] * x + R[1, 1] * y + t[1]
            x, y, th = nx, ny, th + dth
            if abs(dth) < 1e-4 and np.hypot(*t) < 1e-4:
                break
        return (x, y, (th + math.pi) % (2 * math.pi) - math.pi), inlier_frac


class Localizer:
    """Fuses odometry increments with scan-matching corrections."""

    def __init__(self, grid: OccupancyGrid | None, start: tuple[float, float, float]) -> None:
        self.matcher = ScanMatcher(grid) if grid is not None else None
        self.pose = start
        self._last_odom: tuple[float, float, float] | None = None
        self.corrections = 0
        self.rejected = 0

    def predict(self, odom: tuple[float, float, float]) -> None:
        if self._last_odom is None:
            self._last_odom = odom
            return
        ox, oy, oth = self._last_odom
        nx, ny, nth = odom
        # odometry increment in the old odom frame, applied to the current estimate
        dx, dy = nx - ox, ny - oy
        c, s = math.cos(-oth), math.sin(-oth)
        lx, ly = c * dx - s * dy, s * dx + c * dy
        dth = (nth - oth + math.pi) % (2 * math.pi) - math.pi
        x, y, th = self.pose
        c2, s2 = math.cos(th), math.sin(th)
        self.pose = (x + c2 * lx - s2 * ly, y + s2 * lx + c2 * ly, (th + dth + math.pi) % (2 * math.pi) - math.pi)
        self._last_odom = odom

    def correct(self, angles: np.ndarray, ranges: np.ndarray) -> bool:
        if self.matcher is None:
            return False
        new, frac = self.matcher.match(self.pose, angles, ranges)
        jump = math.hypot(new[0] - self.pose[0], new[1] - self.pose[1])
        dth = abs((new[2] - self.pose[2] + math.pi) % (2 * math.pi) - math.pi)
        if frac >= 0.5 and jump < 0.5 and dth < 0.5:
            self.pose = new
            self.corrections += 1
            return True
        self.rejected += 1
        return False

    def reset(self, pose: tuple[float, float, float]) -> None:
        self.pose = pose
