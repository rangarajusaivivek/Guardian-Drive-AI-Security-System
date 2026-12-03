"""v3 benchmark: autonomous navigation in the simulated flat.

Runs the real Navigator (A* on the occupancy grid, pure pursuit, lidar ICP localisation, AprilTag
docking) against SimWorld physics with noisy wheel odometry, in real time, and records:
mission times, localisation error vs raw odometry error, docking success, obstacle replanning.

Writes benchmarks/results/navigation.json.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from guardian_drive.autonomy import Navigator, OccupancyGrid, SimWorld, render_tag  # noqa: E402
from guardian_drive.autonomy.world import RES  # noqa: E402
from guardian_drive.config import Config  # noqa: E402
from guardian_drive.drive import DriveController  # noqa: E402
from guardian_drive.hardware import open_camera  # noqa: E402
from guardian_drive.hardware import autonomy_sensors as hs  # noqa: E402
from guardian_drive.hardware.motors import SimMotors  # noqa: E402


def run_mission(nav, world, start_fn, timeout=120.0):
    errs, odo_errs = [], []
    t0 = time.monotonic()
    start_fn()
    n_events = len(nav.events)
    while time.monotonic() - t0 < timeout:
        time.sleep(0.25)
        tx, ty, _ = world.pose.as_tuple()
        ex, ey, _ = nav.loc.pose
        ox, oy, _ = world.odom.as_tuple()
        errs.append(math.hypot(tx - ex, ty - ey))
        odo_errs.append(math.hypot(tx - ox, ty - oy))
        if len(nav.events) > n_events and nav.mission is None:
            break
    res = nav.events[-1]["result"] if len(nav.events) > n_events else "timeout"
    return {"result": res, "time_s": round(time.monotonic() - t0, 1),
            "loc_err_mean_m": round(sum(errs) / len(errs), 3), "loc_err_max_m": round(max(errs), 3),
            "odom_err_end_m": round(odo_errs[-1], 3)}


def main() -> None:
    cfg = Config()
    cfg.camera.backend = "synthetic"
    motors = SimMotors()
    world = SimWorld(motors).start()
    drive = DriveController(motors, hs.WorldDistance(world), cfg.drive)
    drive.cliff = hs.SimCliff(world)
    cam = open_camera(cfg, False, heading_provider=world.compass_heading_deg)
    cam.overlay = lambda f: (lambda v: render_tag(f, *v) if v else None)(world.dock_in_view())
    grid = OccupancyGrid.from_truth(world.grid, RES)
    nav = Navigator(drive, grid, dict(world.places), hs.SimOdometry(world).pose, hs.SimLidar(world).scan,
                    lambda: cam.read()[0], hs.SimBattery(world), cfg.autonomy, world.pose.as_tuple()).start()
    out = {"missions": {}}
    try:
        for place in ("bedroom", "kitchen", "front_door", "hallway"):
            out["missions"][f"goto_{place}"] = run_mission(nav, world, lambda p=place: nav.goto(p))
            print(place, out["missions"][f"goto_{place}"], flush=True)
        out["missions"]["dock"] = run_mission(nav, world, nav.dock, 150)
        out["missions"]["dock"]["docked"] = world.docked
        print("dock", out["missions"]["dock"], flush=True)
        out["missions"]["undock_goto_living_room"] = run_mission(nav, world, lambda: nav.goto("living_room"))
        # obstacle dropped in the robot's path mid-mission
        def with_obstacle():
            nav.goto("bedroom")
            time.sleep(3)
            world.toggle_obstacle(ahead_m=0.5)
        out["missions"]["goto_bedroom_obstacle"] = run_mission(nav, world, with_obstacle)
        out["missions"]["goto_bedroom_obstacle"]["collision_ticks_total"] = world.collisions
        world.dynamic_obstacles.clear()
        print("obstacle", out["missions"]["goto_bedroom_obstacle"], flush=True)
        out["localization"] = {"corrections": nav.loc.corrections, "rejected": nav.loc.rejected}
        out["watchdog_stops"] = drive.status().watchdog_stops
    finally:
        nav.stop()
        cam.stop()
        world.stop()
        drive.close()
    out["setup"] = {"flat_m": [8, 6], "grid_res_m": RES, "lidar_beams": 180, "max_speed": cfg.autonomy.max_speed,
                    "note": "real-time simulation; true pose from SimWorld, estimate from the Navigator"}
    (ROOT / "benchmarks" / "results" / "navigation.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
