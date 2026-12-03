"""Occupancy-grid mapping and A* path planning (v3).

OccupancyGrid keeps log-odds per 5 cm cell. `integrate_scan` ray-traces each lidar beam from the
robot: cells along the beam become more likely free, the cell at the hit more likely occupied.
Planning runs A* (8-connected) on the map inflated by the robot's radius plus a safety margin,
then shortens the path with line-of-sight smoothing.

On a real robot the map is built the same way while you drive around once ("mapping mode"), or
imported from ROS 2 slam_toolbox (a .pgm + .yaml pair) for larger homes.
"""
from __future__ import annotations

import heapq
import io
import math
from pathlib import Path

import cv2
import numpy as np

L_OCC, L_FREE, L_MIN, L_MAX = 0.85, -0.4, -4.0, 4.0


class OccupancyGrid:
    def __init__(self, width_m: float, height_m: float, res: float = 0.05) -> None:
        self.res = res
        self.h, self.w = int(height_m / res) + 1, int(width_m / res) + 1
        self.logodds = np.zeros((self.h, self.w), np.float32)
        self._inflated: tuple[float, np.ndarray] | None = None

    @classmethod
    def from_truth(cls, grid: np.ndarray, res: float) -> "OccupancyGrid":
        m = cls((grid.shape[1] - 1) * res, (grid.shape[0] - 1) * res, res)
        m.logodds[:] = np.where(grid > 0, L_MAX, L_MIN)
        return m

    # ------------------------------------------------------------------ cells
    def to_cell(self, x: float, y: float) -> tuple[int, int]:
        return int(y / self.res), int(x / self.res)

    def to_world(self, i: int, j: int) -> tuple[float, float]:
        return (j + 0.5) * self.res, (i + 0.5) * self.res

    def inside(self, i: int, j: int) -> bool:
        return 0 <= i < self.h and 0 <= j < self.w

    def occupied_mask(self, threshold: float = 0.6) -> np.ndarray:
        return self.logodds > threshold

    def known_mask(self) -> np.ndarray:
        return np.abs(self.logodds) > 0.3

    # ------------------------------------------------------------------ mapping
    def integrate_scan(self, pose: tuple[float, float, float], angles: np.ndarray, ranges: np.ndarray,
                       max_range: float = 6.0) -> None:
        x, y, th = pose
        i0, j0 = self.to_cell(x, y)
        for a, r in zip(angles, ranges):
            hit = np.isfinite(r) and r < max_range
            rr = r if hit else max_range
            ex, ey = x + rr * math.cos(th + a), y + rr * math.sin(th + a)
            i1, j1 = self.to_cell(ex, ey)
            n = max(abs(i1 - i0), abs(j1 - j0), 1)
            ii = np.linspace(i0, i1, n + 1).round().astype(int)
            jj = np.linspace(j0, j1, n + 1).round().astype(int)
            ok = (ii >= 0) & (ii < self.h) & (jj >= 0) & (jj < self.w)
            ii, jj = ii[ok], jj[ok]
            if len(ii) == 0:
                continue
            free_i, free_j = (ii[:-1], jj[:-1]) if hit else (ii, jj)
            self.logodds[free_i, free_j] += L_FREE
            if hit:
                self.logodds[ii[-1], jj[-1]] += L_OCC
        np.clip(self.logodds, L_MIN, L_MAX, out=self.logodds)
        self._inflated = None

    def mark_obstacles(self, points: list[tuple[float, float]]) -> None:
        for x, y in points:
            i, j = self.to_cell(x, y)
            if self.inside(i, j):
                self.logodds[i, j] = L_MAX
        self._inflated = None

    def inflated(self, radius_m: float) -> np.ndarray:
        """Blocked cells for planning: occupied (and, conservatively, unknown) grown by radius."""
        if self._inflated is not None and self._inflated[0] == radius_m:
            return self._inflated[1]
        occ = self.occupied_mask().astype(np.uint8)
        k = max(1, int(math.ceil(radius_m / self.res)))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
        blocked = cv2.dilate(occ, kernel) > 0
        self._inflated = (radius_m, blocked)
        return blocked

    # ------------------------------------------------------------------ io
    def save(self, path: Path) -> None:
        np.savez_compressed(path, logodds=self.logodds, res=self.res)

    @classmethod
    def load(cls, path: Path) -> "OccupancyGrid":
        d = np.load(path)
        res = float(d["res"])
        m = cls((d["logodds"].shape[1] - 1) * res, (d["logodds"].shape[0] - 1) * res, res)
        m.logodds = d["logodds"].astype(np.float32)
        return m

    def to_png(self) -> bytes:
        """Grey = unknown, white = free, black = occupied. Row 0 at the bottom (y up)."""
        img = np.full(self.logodds.shape, 205, np.uint8)
        img[self.logodds < -0.3] = 250
        img[self.logodds > 0.6] = 25
        ok, buf = cv2.imencode(".png", np.flipud(img))
        return buf.tobytes()


# ============================================================================ planning
def astar(blocked: np.ndarray, start: tuple[int, int], goal: tuple[int, int],
          max_expansions: int = 400_000) -> list[tuple[int, int]] | None:
    h, w = blocked.shape
    if not (0 <= goal[0] < h and 0 <= goal[1] < w) or blocked[goal]:
        return None
    prefix: list[tuple[int, int]] = []
    if blocked[start]:
        # Robot is inside the safety band (e.g. docked against a wall): plan from the nearest free cell.
        free = nearest_free(blocked, start, max_cells=12)
        if free is None:
            return None
        prefix, start = [start], free
    SQ2 = math.sqrt(2)
    moves = [(-1, 0, 1), (1, 0, 1), (0, -1, 1), (0, 1, 1), (-1, -1, SQ2), (-1, 1, SQ2), (1, -1, SQ2), (1, 1, SQ2)]
    g = {start: 0.0}
    came: dict = {}
    heur = lambda c: math.hypot(c[0] - goal[0], c[1] - goal[1])  # noqa: E731
    openq = [(heur(start), start)]
    closed = set()
    n = 0
    while openq:
        _, cur = heapq.heappop(openq)
        if cur == goal:
            path = [cur]
            while cur in came:
                cur = came[cur]
                path.append(cur)
            return prefix + path[::-1]
        if cur in closed:
            continue
        closed.add(cur)
        n += 1
        if n > max_expansions:
            return None
        for di, dj, c in moves:
            nb = (cur[0] + di, cur[1] + dj)
            if not (0 <= nb[0] < h and 0 <= nb[1] < w) or blocked[nb] or nb in closed:
                continue
            if di and dj and (blocked[cur[0] + di, cur[1]] or blocked[cur[0], cur[1] + dj]):
                continue  # no corner cutting
            ng = g[cur] + c
            if ng < g.get(nb, 1e18):
                g[nb] = ng
                came[nb] = cur
                heapq.heappush(openq, (ng + heur(nb), nb))
    return None


def nearest_free(blocked: np.ndarray, cell: tuple[int, int], max_cells: int = 12) -> tuple[int, int] | None:
    h, w = blocked.shape
    best, best_d = None, 1e9
    for di in range(-max_cells, max_cells + 1):
        for dj in range(-max_cells, max_cells + 1):
            i, j = cell[0] + di, cell[1] + dj
            if 0 <= i < h and 0 <= j < w and not blocked[i, j]:
                d = di * di + dj * dj
                if d < best_d:
                    best, best_d = (i, j), d
    return best


def line_free(blocked: np.ndarray, a: tuple[int, int], b: tuple[int, int]) -> bool:
    n = max(abs(b[0] - a[0]), abs(b[1] - a[1]), 1)
    ii = np.linspace(a[0], b[0], n + 1).round().astype(int)
    jj = np.linspace(a[1], b[1], n + 1).round().astype(int)
    return not blocked[ii, jj].any()


def smooth(blocked: np.ndarray, path: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if len(path) <= 2:
        return path
    out = [path[0]]
    k = 0
    if blocked[path[0]] and len(path) > 1:  # leaving a blocked start: keep the first hop as is
        out.append(path[1])
        k = 1
    while k < len(path) - 1:
        nxt = len(path) - 1
        while nxt > k + 1 and not line_free(blocked, path[k], path[nxt]):
            nxt -= 1
        out.append(path[nxt])
        k = nxt
    return out


def plan(grid: OccupancyGrid, start_xy: tuple[float, float], goal_xy: tuple[float, float],
         radius_m: float = 0.2) -> list[tuple[float, float]] | None:
    blocked = grid.inflated(radius_m)
    s, gcell = grid.to_cell(*start_xy), grid.to_cell(*goal_xy)
    path = astar(blocked, s, gcell)
    if path is None:
        return None
    return [grid.to_world(i, j) for i, j in smooth(blocked, path)]


def png_bytes_io(data: bytes) -> io.BytesIO:
    return io.BytesIO(data)
