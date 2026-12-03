"""Drive controller: every path to the motors goes through here.

Safety features the original Arduino version lacked:
  * Dead-man watchdog - motors stop if no command arrives within `watchdog_ms`
    (Wi-Fi drop, closed browser tab, crashed client). The original kept driving.
  * Server-side speed cap - clients cannot exceed `max_speed`.
  * Obstacle stop - forward motion is blocked when the ultrasonic sensor sees
    something closer than `obstacle_stop_cm`; turning and reversing still work.
  * Latched emergency stop - blocks all motion until explicitly released.
  * Patrol mode - follows a timed route, pauses itself when a threat appears,
    and hands control back immediately on any manual input.
"""
from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass

log = logging.getLogger(__name__)

# (left, right) wheel multipliers for named patrol / button commands
NAMED_COMMANDS: dict[str, tuple[float, float]] = {
    "forward": (1.0, 1.0),
    "backward": (-1.0, -1.0),
    "left": (-0.7, 0.7),    # spin in place - both sides drive (original only drove one side)
    "right": (0.7, -0.7),
    "pause": (0.0, 0.0),
    "stop": (0.0, 0.0),
}


@dataclass
class DriveStatus:
    left: float
    right: float
    distance_cm: float
    obstacle: bool
    estop: bool
    patrolling: bool
    patrol_paused: bool
    watchdog_stops: int
    blocked_commands: int
    max_speed: float


class DriveController:
    def __init__(self, motors, distance_sensor, cfg) -> None:
        self.motors = motors
        self.sensor = distance_sensor
        self.cfg = cfg
        self._lock = threading.RLock()
        self._last_cmd = 0.0
        self._estop = False
        self._distance = math.inf
        self.watchdog_stops = 0
        self.blocked_commands = 0
        self.last_manual = 0.0          # monotonic time of the last manual (dashboard) command
        self.cliff = None               # v3: object with state() -> (front_cliff, rear_cliff)
        self.cliff_stops = 0
        self._running = True
        self._patrol_thread: threading.Thread | None = None
        self._patrol_stop = threading.Event()
        self._patrol_pause_until = 0.0
        # The sensor gets its own thread: a real HC-SR04 read can block for tens of
        # milliseconds, and the watchdog must never wait on I/O. (Found by the HIL
        # simulation: with a shared loop the stop latency grew from ~300 to ~660 ms.)
        self._sensor_thread = threading.Thread(target=self._sensor_loop, name="drive-sensor", daemon=True)
        self._sensor_thread.start()
        self._watchdog = threading.Thread(target=self._watchdog_loop, name="drive-watchdog", daemon=True)
        self._watchdog.start()

    # ------------------------------------------------------------------
    @property
    def obstacle(self) -> bool:
        return self._distance < self.cfg.obstacle_stop_cm

    def _apply(self, left: float, right: float) -> tuple[float, float]:
        """Clamp, cap and safety-filter, then drive. Caller holds the lock."""
        cap = max(0.0, min(1.0, self.cfg.max_speed))
        left, right = float(left), float(right)
        if not (math.isfinite(left) and math.isfinite(right)):
            left = right = 0.0  # NaN/inf must never reach min/max (min(1, nan) == 1 -> full speed!)
        left = max(-1.0, min(1.0, left)) * cap
        right = max(-1.0, min(1.0, right)) * cap
        front_cliff, rear_cliff = (False, False)
        if self.cliff is not None:
            try:
                front_cliff, rear_cliff = self.cliff.state()
            except Exception:
                front_cliff = rear_cliff = True  # sensor failure: fail safe, no translation
        if self._estop:
            left = right = 0.0
        elif (front_cliff and (left + right) > 0.05) or (rear_cliff and (left + right) < -0.05):
            # No floor ahead (stairs): never drive towards it; turning in place is still allowed.
            turn = (left - right) / 2
            left, right = turn, -turn
            self.cliff_stops += 1
        elif self.obstacle and (left + right) > 0.05:
            # Block the forward component only; allow spinning away from the obstacle.
            turn = (left - right) / 2
            left, right = turn, -turn
            self.blocked_commands += 1
        self.motors.set(left, right)
        return left, right

    def command(self, left: float, right: float, *, manual: bool = True) -> tuple[float, float]:
        """Drive with wheel speeds in [-1, 1]. Manual input cancels patrol."""
        if manual:
            self.last_manual = time.monotonic()
        if manual and self.patrolling:
            self.stop_patrol()
        with self._lock:
            self._last_cmd = time.monotonic()
            return self._apply(left, right)

    def named(self, name: str, speed: float = 1.0, *, manual: bool = True) -> tuple[float, float]:
        l, r = NAMED_COMMANDS.get(name, (0.0, 0.0))
        return self.command(l * speed, r * speed, manual=manual)

    def heartbeat(self) -> None:
        """Keep the current motion alive (client holds a key down)."""
        with self._lock:
            self._last_cmd = time.monotonic()

    def stop(self) -> None:
        with self._lock:
            self._last_cmd = time.monotonic()
            self.motors.stop()

    def emergency_stop(self) -> None:
        self.stop_patrol()
        with self._lock:
            self._estop = True
            self.motors.stop()
        log.warning("EMERGENCY STOP engaged")

    def release_estop(self) -> None:
        with self._lock:
            self._estop = False
        log.info("Emergency stop released")

    # ------------------------------------------------------------------
    def _sensor_loop(self) -> None:
        while self._running:
            try:
                self._distance = self.sensor.read_cm()
            except Exception:
                self._distance = math.inf
            time.sleep(0.03)

    def _watchdog_loop(self) -> None:
        timeout = self.cfg.watchdog_ms / 1000.0
        while self._running:
            with self._lock:
                left, right = self.motors.state
                moving = abs(left) > 1e-3 or abs(right) > 1e-3
                if moving and time.monotonic() - self._last_cmd > timeout:
                    self.motors.stop()
                    self.watchdog_stops += 1
                    log.info("Watchdog stop: no drive command for %.0f ms", timeout * 1000)
                elif moving and ((self.obstacle and (left + right) > 0.05) or self._cliff_now(left, right)):
                    self._apply(left / max(self.cfg.max_speed, 1e-6), right / max(self.cfg.max_speed, 1e-6))
            time.sleep(0.02)

    def _cliff_now(self, left: float, right: float) -> bool:
        if self.cliff is None:
            return False
        try:
            f, r = self.cliff.state()
        except Exception:
            return True
        return (f and (left + right) > 0.05) or (r and (left + right) < -0.05)

    # ------------------------------------------------------------------
    @property
    def patrolling(self) -> bool:
        return self._patrol_thread is not None and self._patrol_thread.is_alive()

    def start_patrol(self) -> bool:
        if self.patrolling or self._estop:
            return False
        self._patrol_stop.clear()
        self._patrol_thread = threading.Thread(target=self._patrol_loop, name="patrol", daemon=True)
        self._patrol_thread.start()
        log.info("Patrol started")
        return True

    def stop_patrol(self) -> None:
        if self.patrolling:
            self._patrol_stop.set()
            if threading.current_thread() is not self._patrol_thread:
                self._patrol_thread.join(timeout=2)
            log.info("Patrol stopped")
        self._patrol_thread = None
        self.stop()

    def pause_patrol(self, seconds: float) -> None:
        """Hold position (e.g. to watch a detected intruder)."""
        self._patrol_pause_until = max(self._patrol_pause_until, time.monotonic() + seconds)

    def _patrol_loop(self) -> None:
        route = [(str(c), float(s)) for c, s in self.cfg.patrol_route] or [("pause", 5.0)]
        speed = self.cfg.patrol_speed
        while not self._patrol_stop.is_set():
            for name, seconds in route:
                end = time.monotonic() + seconds
                while time.monotonic() < end:
                    if self._patrol_stop.is_set():
                        return
                    if time.monotonic() < self._patrol_pause_until:
                        self.command(0, 0, manual=False)
                        end += 0.05  # paused time doesn't count against the step
                    else:
                        self.named(name, speed, manual=False)
                    time.sleep(0.05)

    # ------------------------------------------------------------------
    def status(self) -> DriveStatus:
        left, right = self.motors.state
        return DriveStatus(
            left=round(left, 3), right=round(right, 3),
            distance_cm=round(self._distance, 1) if math.isfinite(self._distance) else -1,
            obstacle=self.obstacle, estop=self._estop, patrolling=self.patrolling,
            patrol_paused=time.monotonic() < self._patrol_pause_until,
            watchdog_stops=self.watchdog_stops, blocked_commands=self.blocked_commands,
            max_speed=self.cfg.max_speed,
        )

    def close(self) -> None:
        self.stop_patrol()
        self._running = False
        self._watchdog.join(timeout=1)
        self._sensor_thread.join(timeout=1)
        self.motors.stop()
