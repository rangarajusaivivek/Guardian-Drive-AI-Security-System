"""Navigator: missions, path following, docking and battery management (v3).

Missions
  goto(place)            plan with A* on the map, follow with pure pursuit
  patrol(places, loop)   visit places in order, look around at each, repeat
  dock()                 go to the dock approach point, then visual docking
  investigate(place)     (v4) go somewhere because another camera saw something

Every motor command goes through DriveController (manual=False), so the watchdog, speed cap,
obstacle stop, cliff stop and e-stop still apply. Manual input from the dashboard cancels the
mission. When the battery drops below `low_battery_pct` the robot docks by itself and resumes
the interrupted patrol once charged.
"""
from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from .docking import DockingController, TagDetector
from .localization import Localizer
from .mapping import OccupancyGrid, plan

log = logging.getLogger(__name__)

WHEEL_BASE = 0.15
VMAX = 0.5


@dataclass
class Mission:
    kind: str                       # goto | patrol | dock | investigate | undock
    targets: list[str] = field(default_factory=list)
    loop: bool = False
    reason: str = ""
    started: float = field(default_factory=time.time)
    index: int = 0
    result: str = ""


class Navigator:
    def __init__(self, drive, grid: OccupancyGrid, places: dict, odom_source, lidar_source=None,
                 frame_source=None, battery=None, cfg=None, start_pose=(0.6, 0.6, math.pi / 2)) -> None:
        self.drive = drive
        self.grid = grid
        self.places = places
        self.odom_source = odom_source
        self.lidar_source = lidar_source
        self.frame_source = frame_source
        self.battery = battery
        self.cfg = cfg
        self.loc = Localizer(grid, start_pose)
        self.tags = TagDetector()
        self.docker = DockingController()
        self.max_speed = getattr(cfg, "max_speed", 0.6) if cfg else 0.6
        self.low_battery = getattr(cfg, "low_battery_pct", 20.0) if cfg else 20.0
        self.resume_battery = getattr(cfg, "resume_battery_pct", 90.0) if cfg else 90.0
        self.mission: Mission | None = None
        self.suspended: Mission | None = None
        self.path: list[tuple[float, float]] = []
        self.state = "idle"
        self.message = ""
        self.events: list[dict] = []        # mission results for the dashboard / alerts
        self._pause_until = 0.0
        self._lock = threading.RLock()
        self._running = False
        self._last_plan = 0.0
        self._dwell_until = 0.0
        self._last_scan: tuple[np.ndarray, np.ndarray] | None = None
        self.listeners: list = []           # fn(event dict)

    # ------------------------------------------------------------------ public API
    def start(self) -> "Navigator":
        self._running = True
        threading.Thread(target=self._loop, name="navigator", daemon=True).start()
        return self

    def stop(self) -> None:
        self._running = False

    def goto(self, place: str) -> None:
        self._begin(Mission("goto", [place]))

    def patrol(self, places: list[str], loop: bool = True) -> None:
        self._begin(Mission("patrol", list(places), loop=loop))

    def dock(self) -> None:
        self._begin(Mission("dock", ["dock_approach"]))

    def investigate(self, place: str, reason: str) -> None:
        self._begin(Mission("investigate", [place], reason=reason))

    def cancel(self, why: str = "cancelled") -> None:
        with self._lock:
            if self.mission:
                self._finish(why)
            self.docker.abort()
            self.state = "idle"
        self.drive.command(0, 0, manual=False)

    def pause(self, seconds: float) -> None:
        self._pause_until = max(self._pause_until, time.monotonic() + seconds)

    def set_pose(self, x: float, y: float, theta: float) -> None:
        self.loc.reset((x, y, theta))

    # ------------------------------------------------------------------ internals
    def _begin(self, m: Mission) -> None:
        unknown = [t for t in m.targets if t not in self.places]
        if unknown:
            raise ValueError(f"unknown place(s): {', '.join(unknown)}")
        with self._lock:
            self.docker.abort()
            self.mission = m
            self.path = []
            self._last_plan = 0.0
            self.state = "planning"
            self._mission_started_mono = time.monotonic()
        log.info("Mission: %s %s %s", m.kind, m.targets, m.reason)

    def _finish(self, result: str) -> None:
        m = self.mission
        if m is None:
            return
        m.result = result
        ev = {"type": "mission", "kind": m.kind, "targets": m.targets, "result": result, "reason": m.reason,
              "ts": time.time()}
        self.events.append(ev)
        self.events = self.events[-50:]
        for fn in list(self.listeners):
            try:
                fn(ev)
            except Exception:
                log.exception("mission listener failed")
        self.mission = None
        self.path = []

    @property
    def pose(self) -> tuple[float, float, float]:
        return self.loc.pose

    def _loop(self) -> None:
        tick = 0
        while self._running:
            t0 = time.monotonic()
            try:
                self._tick(tick)
            except Exception:
                log.exception("navigator tick failed")
            tick += 1
            time.sleep(max(0.0, 0.1 - (time.monotonic() - t0)))

    def _tick(self, tick: int) -> None:
        self.loc.predict(self.odom_source())
        if self.lidar_source is not None and tick % 2 == 0:
            scan = self.lidar_source()
            if scan is not None:
                self._last_scan = scan
                self.loc.correct(*scan)
        charging = bool(self.battery and self.battery.charging)
        pct = self.battery.percent if self.battery else 100.0

        with self._lock:
            # battery management: dock when low, resume when charged
            if self.battery and not charging and pct < self.low_battery and \
                    (self.mission is None or self.mission.kind not in ("dock",)):
                if self.mission and self.mission.kind == "patrol":
                    self.suspended = self.mission
                log.warning("Battery %.0f%% - returning to dock", pct)
                self.mission = None
                self._begin(Mission("dock", ["dock_approach"], reason="low battery"))
            if charging and self.suspended and pct >= self.resume_battery:
                m, self.suspended = self.suspended, None
                log.info("Charged to %.0f%% - resuming patrol", pct)
                self._begin(Mission(m.kind, m.targets, m.loop, m.reason, index=m.index))

            m = self.mission
            if self.drive.last_manual > getattr(self, "_mission_started_mono", 0) and m is not None:
                self._finish("cancelled by manual control")
                self.docker.abort()
                self.state = "idle"
                return
            if m is None:
                if self.docker.state == "docked" or charging:
                    self.state = "docked" if charging else self.state
                elif self.state not in ("idle", "failed"):
                    self.state = "idle"
                return
            if time.monotonic() < self._pause_until:
                self.state = "paused"
                self.drive.command(0, 0, manual=False)
                return

            # docking phase (after reaching the approach point)
            if m.kind == "dock" and self.state in ("docking",):
                frame = self.frame_source() if self.frame_source else None
                obs = self.tags.detect(frame) if frame is not None else None
                l, r = self.docker.step(obs, charging)
                if self.docker.state == "docked":
                    self.drive.command(0, 0, manual=False)
                    self.state = "docked"
                    self._finish("docked")
                    return
                if self.docker.state == "failed":
                    self.drive.command(0, 0, manual=False)
                    self.state = "failed"
                    self._finish("docking failed - tag not found or no charger contact")
                    return
                self.drive.command(l, r, manual=False)
                return

            # leaving the dock: reverse out first, otherwise the wall blocks every plan
            if charging and self.state != "undocking":
                self.state = "undocking"
                self._undock_until = time.monotonic() + 1.5
            if self.state == "undocking":
                if time.monotonic() < self._undock_until:
                    self.drive.command(-0.5, -0.5, manual=False)
                    return
                self.state = "planning"

            # dwell (look around) at patrol points
            if time.monotonic() < self._dwell_until:
                self.state = "looking"
                self.drive.command(-0.35, 0.35, manual=False)  # slow spin to scan the room
                return

            target = self.places[m.targets[m.index]]
            x, y, th = self.loc.pose
            if math.hypot(target.x - x, target.y - y) < 0.15:
                self._arrived(m, target, th)
                return
            if not self.path or time.monotonic() - self._last_plan > 3.0 or self._blocked_ahead():
                self._replan(target)
                if not self.path:
                    return
            self.state = "driving"
            self.drive.command(*self._pursuit(), manual=False)

    def _arrived(self, m: Mission, target, th: float) -> None:
        self.path = []
        if m.kind == "dock":
            # face the dock, then hand over to visual servoing
            err = (target.theta - th + math.pi) % (2 * math.pi) - math.pi
            if abs(err) > 0.2:
                w = max(-0.6, min(0.6, 1.5 * err))
                self.drive.command(-w, w, manual=False)
                self.state = "aligning"
                return
            self.docker.start()
            self.state = "docking"
            return
        if m.kind == "investigate":
            self._dwell_until = time.monotonic() + 6.0  # look around so the cameras/AI can confirm
            self.state = "looking"
            self._finish(f"arrived at {m.targets[0]}")
            return
        if m.kind == "patrol":
            self._dwell_until = time.monotonic() + 4.0
            m.index += 1
            if m.index >= len(m.targets):
                if m.loop:
                    m.index = 0
                else:
                    self._finish("patrol complete")
            return
        self.drive.command(0, 0, manual=False)
        self.state = "idle"
        self._finish(f"arrived at {m.targets[0]}")

    def _replan(self, target) -> None:
        g = self.grid
        if self._last_scan is not None:
            g = self._with_live_obstacles()
        p = plan(g, self.loc.pose[:2], (target.x, target.y), radius_m=0.18)
        self._last_plan = time.monotonic()
        if p is None:
            self.state = "blocked"
            self.message = f"no path to {target.name}"
            self.drive.command(0, 0, manual=False)
            if not hasattr(self, "_blocked_since") or self._blocked_since is None:
                self._blocked_since = time.monotonic()
            elif time.monotonic() - self._blocked_since > 15:
                self._blocked_since = None
                self._finish(f"no path to {target.name}")
            return
        self._blocked_since = None
        self.path = p[1:] if len(p) > 1 else p
        self.message = ""

    def _with_live_obstacles(self) -> OccupancyGrid:
        """Copy of the map with obstacles the lidar sees right now (people, boxes, closed doors)."""
        a, r = self._last_scan
        x, y, th = self.loc.pose
        ok = np.isfinite(r) & (r < 2.0)
        pts = [(x + rr * math.cos(th + aa), y + rr * math.sin(th + aa)) for aa, rr in zip(a[ok], r[ok])]
        g = OccupancyGrid.__new__(OccupancyGrid)
        g.__dict__.update(self.grid.__dict__)
        g.logodds = self.grid.logodds.copy()
        g._inflated = None
        g.mark_obstacles(pts)
        return g

    def _blocked_ahead(self) -> bool:
        if self._last_scan is None or not self.path:
            return False
        a, r = self._last_scan
        front = np.abs(a) < 0.35
        return bool(np.any(r[front] < 0.3))

    def _pursuit(self) -> tuple[float, float]:
        x, y, th = self.loc.pose
        # drop waypoints we've reached; pick a lookahead point
        while len(self.path) > 1 and math.hypot(self.path[0][0] - x, self.path[0][1] - y) < 0.2:
            self.path.pop(0)
        tx, ty = self.path[0]
        ang = (math.atan2(ty - y, tx - x) - th + math.pi) % (2 * math.pi) - math.pi
        dist = math.hypot(tx - x, ty - y)
        if abs(ang) > 0.6:  # turn on the spot first
            w = math.copysign(min(1.2, 2.0 * abs(ang)), ang)
            v = 0.0
        else:
            v = min(self.max_speed * VMAX, 0.4 * dist + 0.06)
            w = 2.2 * ang
        left = (v - w * WHEEL_BASE / 2) / VMAX
        right = (v + w * WHEEL_BASE / 2) / VMAX
        m = max(1.0, abs(left), abs(right))
        return left / m, right / m

    # ------------------------------------------------------------------ status
    def status(self) -> dict:
        x, y, th = self.loc.pose
        m = self.mission
        return {
            "state": self.state, "message": self.message,
            "pose": [round(x, 3), round(y, 3), round(th, 3)],
            "mission": None if m is None else {"kind": m.kind, "targets": m.targets, "index": m.index,
                                                "reason": m.reason},
            "path": [[round(px, 2), round(py, 2)] for px, py in self.path[:60]],
            "docking": self.docker.state,
            "battery": None if self.battery is None else {"percent": round(self.battery.percent, 1),
                                                          "charging": self.battery.charging},
            "localization": {"corrections": self.loc.corrections, "rejected": self.loc.rejected},
            "suspended": self.suspended.kind if self.suspended else None,
        }
