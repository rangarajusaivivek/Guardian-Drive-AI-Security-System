import time
from datetime import datetime

import numpy as np
import pytest

from guardian_drive.security import AnomalyModel, ThreatEngine, in_quiet_hours, parse_zones
from guardian_drive.security.anomaly import FEATURES
from guardian_drive.vision import Detection, TamperState, Tracker

NOON = datetime(2026, 6, 10, 12, 0).timestamp()
NIGHT = datetime(2026, 6, 10, 2, 0).timestamp()


def make_engine(cfg, zones=None):
    cfg.threats.alert_cooldown_seconds = 30
    return ThreatEngine(cfg.threats, parse_zones(zones or []))


def frame(tracker, dets, now):
    tracks = tracker.update(dets, now)
    return dets, tracks


# ------------------------------------------------------------------ zones
def test_zone_point_in_polygon():
    z = parse_zones([{"name": "door", "points": [[0.5, 0.5], [1, 0.5], [1, 1], [0.5, 1]]}])[0]
    assert z.contains(0.75, 0.75)
    assert not z.contains(0.25, 0.75)


@pytest.mark.parametrize("bad", [
    [{"name": "x", "points": [[0, 0], [1, 1]]}],                 # too few points
    [{"name": "x", "points": [[0, 0], [2, 0], [1, 1]]}],         # out of range
    [{"name": "x", "points": [[0, 0], "oops", [1, 1]]}],         # malformed
    "not a list",
])
def test_zone_validation_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        parse_zones(bad)


def test_quiet_hours_wrap_midnight():
    assert in_quiet_hours(NIGHT, "22:00", "06:00")
    assert not in_quiet_hours(NOON, "22:00", "06:00")
    assert in_quiet_hours(NOON, "09:00", "17:00")


# ------------------------------------------------------------------ threat engine
def test_zone_intrusion_alerts_once_per_cooldown(cfg):
    eng = make_engine(cfg, [{"name": "door", "points": [[0.5, 0.5], [1, 0.5], [1, 1], [0.5, 1]]}])
    tr = Tracker()
    alerts = []
    for i in range(10):
        d = Detection("person", 0.9, (0.6, 0.5, 0.7, 0.9))   # feet at (0.65, 0.9) - inside
        dets, tracks = frame(tr, [d], NOON + i)
        alerts += [t for t in eng.evaluate(dets, tracks, armed=True, now=NOON + i) if t.alert]
    assert [a.kind for a in alerts] == ["zone_intrusion"]
    assert alerts[0].zone == "door" and alerts[0].score == 60


def test_person_outside_zone_is_low_threat_by_day(cfg):
    eng = make_engine(cfg, [{"name": "door", "points": [[0.5, 0.5], [1, 0.5], [1, 1], [0.5, 1]]}])
    tr = Tracker()
    for i in range(3):
        dets, tracks = frame(tr, [Detection("person", 0.9, (0.1, 0.2, 0.2, 0.6))], NOON + i)
        threats = eng.evaluate(dets, tracks, armed=True, now=NOON + i)
    assert {t.kind for t in threats} == {"person"}
    assert not any(t.alert for t in threats)


def test_quiet_hours_raise_scores(cfg):
    eng = make_engine(cfg)
    tr = Tracker()
    for i in range(3):
        dets, tracks = frame(tr, [Detection("person", 0.9, (0.1, 0.2, 0.2, 0.6))], NIGHT + i)
        threats = eng.evaluate(dets, tracks, armed=True, now=NIGHT + i)
    assert threats[0].score == 55


def test_loitering(cfg):
    cfg.threats.loiter_seconds = 10
    eng = make_engine(cfg)
    tr = Tracker()
    kinds = set()
    for i in range(15):
        dets, tracks = frame(tr, [Detection("person", 0.9, (0.1, 0.2, 0.2, 0.6))], NOON + i)
        kinds |= {t.kind for t in eng.evaluate(dets, tracks, armed=True, now=NOON + i) if t.alert}
    assert "loitering" in kinds


def test_disarmed_never_alerts_except_tamper(cfg):
    eng = make_engine(cfg, [{"name": "door", "points": [[0, 0], [1, 0], [1, 1], [0, 1]]}])
    tr = Tracker()
    for i in range(3):
        dets, tracks = frame(tr, [Detection("person", 0.9, (0.4, 0.2, 0.5, 0.6))], NOON + i)
        threats = eng.evaluate(dets, tracks, armed=False, now=NOON + i)
    assert threats and not any(t.alert for t in threats)
    assert eng.level(NOON + 3) == 0
    t = eng.evaluate([], [], TamperState(True, "covered"), armed=False, now=NOON + 4)
    assert t[0].kind == "camera_tamper" and t[0].alert


def test_dangerous_object_needs_a_person(cfg):
    eng = make_engine(cfg)
    tr = Tracker()
    for i in range(3):
        knife = Detection("knife", 0.8, (0.5, 0.5, 0.55, 0.6))
        dets, tracks = frame(tr, [knife], NOON + i)
        assert not any(t.kind == "dangerous_object" for t in eng.evaluate(dets, tracks, now=NOON + i))
    for i in range(3, 6):
        dets, tracks = frame(tr, [Detection("knife", 0.8, (0.5, 0.5, 0.55, 0.6)),
                                  Detection("person", 0.9, (0.4, 0.2, 0.6, 0.9))], NOON + i)
        threats = eng.evaluate(dets, tracks, now=NOON + i)
    assert any(t.kind == "dangerous_object" and t.score == 75 for t in threats)


def test_threat_level_decays(cfg):
    eng = make_engine(cfg)
    eng.evaluate([], [], TamperState(True, "covered"), now=NOON)
    assert eng.level(NOON) == pytest.approx(70)
    assert eng.level(NOON + 10) == pytest.approx(35)


# ------------------------------------------------------------------ anomaly model
def _normal_window(rng, hour):
    lt_hour = hour + rng.uniform(0, 1)
    busy = 8 <= hour <= 19
    return {
        "hour_sin": np.sin(2 * np.pi * lt_hour / 24), "hour_cos": np.cos(2 * np.pi * lt_hour / 24),
        "weekend": 0.0,
        "mean_people": rng.uniform(0, 1.5) if busy else 0.0,
        "max_people": float(rng.integers(0, 3)) if busy else 0.0,
        "new_tracks": float(rng.integers(0, 5)) if busy else 0.0,
        "mean_motion": rng.uniform(0.0, 0.05) if busy else rng.uniform(0, 0.003),
        "max_motion": rng.uniform(0.02, 0.1) if busy else rng.uniform(0, 0.006),
        "mean_speed": rng.uniform(0, 0.1) if busy else 0.0,
        "dwell_max": rng.uniform(0, 1) if busy else 0.0,
    }


def test_anomaly_model_flags_busy_night(tmp_path):
    rng = np.random.default_rng(0)
    m = AnomalyModel(tmp_path, min_samples=50, contamination=0.02)
    for _ in range(12):  # ~12 simulated days, one window per hour
        for h in range(24):
            m.add_sample(_normal_window(rng, h))
    assert m.train()
    assert m.trained and (tmp_path / "model.joblib").is_file()

    quiet_night = _normal_window(rng, 3)
    busy_night = {**_normal_window(rng, 3), "mean_people": 2.0, "max_people": 3.0, "new_tracks": 4.0,
                  "mean_motion": 0.06, "max_motion": 0.15, "mean_speed": 0.08, "dwell_max": 3.0}
    s_quiet, a_quiet = m.score(quiet_night)
    s_busy, a_busy = m.score(busy_night)
    assert a_busy and not a_quiet
    assert s_busy > s_quiet

    # Persists and reloads
    m2 = AnomalyModel(tmp_path, min_samples=50)
    assert m2.trained and m2.score(busy_night)[1]


def test_anomaly_window_closes_and_collects(tmp_path):
    m = AnomalyModel(tmp_path, window_seconds=5, min_samples=1000)
    t0 = time.time()
    m.window.reset(t0)
    assert m.observe(t0 + 1, people=1, track_ids=[1], motion=0.01, speeds=[0.05], dwell=1) is None
    r = m.observe(t0 + 6, people=0, track_ids=[], motion=0.0, speeds=[], dwell=0)
    assert r is not None and not r.trained
    assert set(r.features) == set(FEATURES)
    assert m.n_samples == 1


def test_clock_jumping_backwards_is_safe(cfg):
    # A Pi has no RTC: NTP can move the clock by months at boot.
    eng = make_engine(cfg)
    eng.evaluate([], [], TamperState(True, "covered"), now=NOON)
    assert eng.level(NOON - 86400 * 180) == pytest.approx(70)  # no OverflowError
