"""v3: autonomy, sound events, backup alerts, Edge TPU fallback and integration."""
import json
import math
import time
from pathlib import Path

import numpy as np
import pytest

from guardian_drive.alerts_backup import (BackupAlerts, LoraChannel, Outbox, SmsChannel, AtSerial,
                                          compact, verify_lora)
from guardian_drive.audio import (SR, AlarmPatternDetector, GlassClassifier, SoundMonitor, SyntheticAudio,
                                  make_sound)
from guardian_drive.autonomy import OccupancyGrid, SimWorld
from guardian_drive.autonomy.mapping import astar, plan
from guardian_drive.autonomy.localization import ScanMatcher
from guardian_drive.autonomy.world import RES
from guardian_drive.hardware.motors import SimMotors
from guardian_drive.security.threats import Threat

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ sound
def _feed(det, x, block=1600):
    out = []
    for i in range(0, len(x) - block + 1, block):
        r = det.feed(x[i:i + block])
        if r:
            out.append(r)
    return out


def test_alarm_patterns_detected():
    rng = np.random.default_rng(0)
    assert "smoke_alarm" in _feed(AlarmPatternDetector(), make_sound("smoke_alarm", rng))
    assert "co_alarm" in _feed(AlarmPatternDetector(), make_sound("co_alarm", rng))


def test_alarm_detector_ignores_noise_and_speechlike_tones():
    rng = np.random.default_rng(1)
    noise = rng.normal(0, 0.05, SR * 8).astype(np.float32)
    assert _feed(AlarmPatternDetector(), noise) == []
    t = np.arange(SR * 8) / SR
    steady = (0.3 * np.sin(2 * np.pi * 3100 * t)).astype(np.float32)  # a continuous beep is not T3/T4
    assert "smoke_alarm" not in _feed(AlarmPatternDetector(), steady)


def test_glass_model_ships_and_scores():
    clf = GlassClassifier(ROOT / "models" / "glass_gbm.json")
    rng = np.random.default_rng(2)
    p_glass = clf.proba(make_sound("glass", rng)[: SR])
    p_quiet = clf.proba(rng.normal(0, 0.003, SR).astype(np.float32))
    assert 0.0 <= p_quiet <= 1.0 and 0.0 <= p_glass <= 1.0
    assert p_glass > p_quiet


def test_sound_monitor_emits_events():
    events = []
    src = SyntheticAudio()
    mon = SoundMonitor(src, None, on_event=lambda k, d: events.append(k))
    src.inject("smoke_alarm")
    for _ in range(24):
        mon.process(src.read(SR // 2))
    assert "smoke_alarm" in events
    src.inject("loud")
    for _ in range(4):
        mon.process(src.read(SR // 2))
    assert "loud_noise" in events


# ------------------------------------------------------------------ backup alerts
class FakeModem:
    def __init__(self, replies):
        self.replies, self.written = list(replies), []

    def reset_input_buffer(self):
        pass

    def write(self, b):
        self.written.append(b)

    def read_until(self, _):
        return self.replies.pop(0) if self.replies else b""


def _threat(sev="critical"):
    t = Threat("person_in_zone", 95 if sev == "critical" else 50, "Person in Front door", "zone")
    assert t.severity == sev
    return t


def test_sms_uses_text_mode_and_ctrl_z():
    modem = FakeModem([b"OK\r\n", b"OK\r\n", b"> ", b"+CMGS: 4\r\nOK\r\n"])
    SmsChannel(AtSerial(modem), ["+15550100"]).send("GD test")
    sent = b"".join(modem.written)
    assert b"AT+CMGF=1" in sent and b'AT+CMGS="+15550100"' in sent and sent.endswith(b"\x1a")


def test_lora_packets_are_authenticated():
    modem = FakeModem([b"+OK\r\n"])
    ch = LoraChannel(AtSerial(modem), 2, "s3cret")
    ch.send("GD CRITICAL 95 person_in_zone: Person, here")
    cmd = modem.written[0].decode().strip()
    assert cmd.startswith("AT+SEND=2,")
    packet = cmd.split(",", 2)[2]
    assert verify_lora(packet, "s3cret") is not None
    assert verify_lora(packet, "wrong") is None
    assert verify_lora(packet.replace("CRITICAL", "LOW"), "s3cret") is None


def test_outbox_failover_and_flush(tmp_path):
    class Ch:
        def __init__(self, name, ok=True):
            self.name, self.ok, self.got = name, ok, []

        def send(self, text):
            if not self.ok:
                raise IOError("no signal")
            self.got.append(text)
            return True

    sms, lora = Ch("sms", ok=False), Ch("lora")
    b = BackupAlerts(Outbox(tmp_path / "o.jsonl"), sms, lora, online=lambda: False)
    assert b.handle_offline(_threat("critical"), 1) == ["lora"]
    assert b.failed == 1
    assert b.handle_offline(_threat("medium"), 2) == ["lora"]  # SMS only for critical/high
    assert len(b.outbox.items()) == 2 and len(compact(_threat())) <= 150
    delivered = []
    assert b.flush(lambda it: delivered.append(it["event_id"])) == 2
    assert delivered == [1, 2] and b.outbox.items() == []


# ------------------------------------------------------------------ mapping / planning / localisation
def test_astar_and_plan_avoid_walls():
    blocked = np.zeros((20, 20), bool)
    blocked[:15, 10] = True
    path = astar(blocked, (0, 0), (0, 19))
    assert path and all(not blocked[p] for p in path)
    assert any(i >= 15 for i, _ in path)  # had to go round the wall
    w = SimWorld(SimMotors())
    grid = OccupancyGrid.from_truth(w.grid, RES)
    a, b = w.places["living_room"], w.places["bedroom"]
    pts = plan(grid, (a.x, a.y), (b.x, b.y))
    assert pts and math.dist(pts[-1], (b.x, b.y)) < 0.15


def test_scan_matcher_recovers_offset():
    w = SimWorld(SimMotors())
    grid = OccupancyGrid.from_truth(w.grid, RES)
    true = (2.0, 2.5, 0.3)
    w.pose.x, w.pose.y, w.pose.theta = true
    angles, ranges = w.lidar()
    guess = (true[0] + 0.12, true[1] - 0.08, true[2] + 0.06)
    est, frac = ScanMatcher(grid).match(guess, angles, ranges)
    assert frac > 0.5
    assert math.dist(est[:2], true[:2]) < 0.05 and abs(est[2] - true[2]) < 0.03


def test_grid_roundtrip(tmp_path):
    w = SimWorld(SimMotors())
    g = OccupancyGrid.from_truth(w.grid, RES)
    g.save(tmp_path / "m.npz")
    g2 = OccupancyGrid.load(tmp_path / "m.npz")
    assert np.array_equal(g.logodds, g2.logodds)
    assert g.to_png()[:4] == b"\x89PNG"


# ------------------------------------------------------------------ Edge TPU fallback
def test_edgetpu_falls_back_to_cpu(cfg):
    from guardian_drive.vision.detector import build_detector
    cfg.detector.backend = "auto"
    cfg.base_dir = ROOT
    cfg.detector.accelerator = "edgetpu"
    det = build_detector(cfg, None)
    assert det is not None  # no Coral attached: CPU model or the motion fallback, never a crash
    assert getattr(det, "accelerator", "cpu") == "cpu"


# ------------------------------------------------------------------ integration
@pytest.fixture
def guardian(cfg):
    from guardian_drive.pipeline import Guardian
    g = Guardian(cfg, {}, real_hardware=False)
    g.start()
    yield g
    g.stop()


def _wait(pred, timeout):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.2)
    return False


def test_sim_guardian_has_v3_components(guardian):
    assert guardian.world is not None and guardian.nav is not None
    assert guardian.sound is not None and guardian.guard is not None
    st = guardian.telemetry()
    assert st["nav"]["battery"] is not None and st["sound"] is not None


def test_sim_smoke_alarm_becomes_threat(guardian):
    guardian.sim_action("smoke")
    assert _wait(lambda: any(e["kind"] == "smoke_alarm" for e in guardian.store.events(20)), 25)


def test_sim_lift_raises_theft_alert(guardian):
    guardian.sim_action("lift")
    assert _wait(lambda: any(e["kind"] == "robot_lifted" for e in guardian.store.events(20)), 15)
    guardian.sim_action("lift")


def test_sim_goto_mission(guardian):
    guardian.nav.goto("kitchen")
    assert _wait(lambda: guardian.nav.mission is None, 60)
    assert guardian.nav.events[-1]["result"].startswith("arrived")


# ================================================================== v4
from guardian_drive.camera_link import CameraLink, sign  # noqa: E402
from guardian_drive.hardware.gps import Geofence, GeofenceMonitor, make_gga, parse_nmea, nmea_checksum_ok  # noqa: E402
from guardian_drive.security import federated as fed  # noqa: E402
from guardian_drive.security import puf as P  # noqa: E402


def test_puf_key_stable_and_unclonable():
    chip, other = P.EmulatedSramPuf(11), P.EmulatedSramPuf(12)
    key, helper = P.enrol(chip, rng=np.random.default_rng(0))
    helper = P.HelperData.from_json(helper.to_json())
    assert all(P.reconstruct(chip, helper, t) == key for t in (-20, 25, 85) for _ in range(5))
    assert P.reconstruct(other, helper) is None


def test_puf_attestation():
    key, _ = P.enrol(P.EmulatedSramPuf(5), rng=np.random.default_rng(1))
    ident = P.PufIdentity(key)
    nonce = b"n" * 32
    rep = ident.attest(nonce, "abc")
    assert P.verify_attestation(ident.public_key(), nonce, rep, "abc")[0]
    assert not P.verify_attestation(ident.public_key(), b"x" * 32, rep)[0]          # replayed to a new nonce
    assert not P.verify_attestation(ident.public_key(), nonce, rep, "other-fw")[0]  # wrong firmware
    other = P.PufIdentity(P.enrol(P.EmulatedSramPuf(6), rng=np.random.default_rng(2))[0])
    assert not P.verify_attestation(other.public_key(), nonce, rep)[0]


def test_secure_aggregation_masks_cancel():
    rng = np.random.default_rng(0)
    homes = []
    for k in range(5):
        s = fed.Stats()
        for _ in range(50):
            s.add(int(rng.integers(0, fed.BUCKETS)), rng.uniform(0, 3, fed.D))
        homes.append(s)
    ids = list(range(5))
    masked = [fed.mask(i, ids, h.vector(), 1) for i, h in zip(ids, homes)]
    assert np.abs(masked[0] - homes[0].vector()).max() > 1e3                    # one upload hides the home
    total = sum(h.vector() for h in homes)
    assert np.allclose(fed.aggregate(masked).vector(), total, rtol=1e-9, atol=1e-5)


def test_federated_prior_scores_intrusion_higher():
    s = fed.Stats()
    rng = np.random.default_rng(3)
    for _ in range(500):
        s.add(0, [0, 0, 0, rng.uniform(0, 0.003), rng.uniform(0, 0.01), 0, 0])   # empty house at night
    m = fed.BaselineModel(None, s)
    assert m.score(0, [1.5, 2, 4, 0.1, 0.3, 120, 1]) > 5 * m.score(0, [0, 0, 0, 0.001, 0.005, 0, 0])


def test_camera_link_hmac_and_replay():
    clock = [1_000_000.0]
    link = CameraLink({"porch": {"secret": "k" * 32, "place": "front_door"}}, now=lambda: clock[0])
    body = json.dumps({"camera": "porch", "kind": "person"}).encode()
    h = sign("k" * 32, body, int(clock[0]))
    alert = link.verify(body, h["X-GD-Timestamp"], h["X-GD-Signature"])
    assert alert["place"] == "front_door"
    with pytest.raises(ValueError, match="replay"):
        link.verify(body, h["X-GD-Timestamp"], h["X-GD-Signature"])
    bad = sign("wrong", body, int(clock[0]))
    with pytest.raises(ValueError, match="signature"):
        link.verify(body, bad["X-GD-Timestamp"], bad["X-GD-Signature"])
    old = sign("k" * 32, body, int(clock[0]) - 300)
    with pytest.raises(ValueError, match="stale"):
        link.verify(body, old["X-GD-Timestamp"], old["X-GD-Signature"])
    forged = body.replace(b"person", b"nothing")
    with pytest.raises(ValueError):
        link.verify(forged, h["X-GD-Timestamp"], h["X-GD-Signature"])


def test_nmea_and_geofence():
    line = "$GPGGA,123519,4807.038,N,01131.000,E,1,08,0.9,545.4,M,46.9,M,,*47"
    assert nmea_checksum_ok(line) and not nmea_checksum_ok(line.replace("545.4", "545.5"))
    f = parse_nmea(line)
    assert abs(f.lat - 48.1173) < 1e-4 and abs(f.lon - 11.516667) < 1e-5 and f.sats == 8
    rmc = parse_nmea("$GPRMC,123519,A,4807.038,N,01131.000,E,022.4,084.4,230394,003.1,W*6A")
    assert rmc.valid and abs(rmc.speed_mps - 11.52) < 0.01
    fence = Geofence([(48.1170, 11.5160), (48.1170, 11.5175), (48.1180, 11.5175), (48.1180, 11.5160)], 3)
    assert fence.contains(48.1175, 11.5167) and not fence.contains(48.1200, 11.5167)
    assert 200 < fence.distance_outside(48.1200, 11.5167) < 250
    events, lifted = [], [False]
    mon = GeofenceMonitor(fence, lambda k, d: events.append(k), lambda: lifted[0])
    for _ in range(3):
        mon.update(parse_nmea(make_gga(48.1175, 11.5167)))
    assert events == []
    for _ in range(3):
        mon.update(parse_nmea(make_gga(48.1200, 11.5167)))
    assert events == ["geofence_exit"]
    lifted[0] = True
    mon.update(parse_nmea(make_gga(48.1200, 11.5167)))
    mon.update(parse_nmea(make_gga(48.1210, 11.5167)))
    assert events[-1] == "robot_moving_while_lifted"
    mon.update(parse_nmea(make_gga(48.1300, 11.5167, sats=2)))  # poor fix is ignored
    assert mon.last.lat < 48.125


def test_investigation_confirms_person(cfg):
    from guardian_drive.config import LinkedCamera
    from guardian_drive.pipeline import Guardian
    cfg.v4.cameras = [LinkedCamera("porch", "living_room")]
    cfg.v4.puf = "emulated"
    g = Guardian(cfg, {"camera_secret_porch": "s" * 32}, real_hardware=False).start()
    try:
        assert g.identity is not None and g.identity.device_id().startswith("gd-")
        body = json.dumps({"camera": "porch", "kind": "person"}).encode()
        h = sign("s" * 32, body)
        inv = g.camera_alert(g.link.verify(body, h["X-GD-Timestamp"], h["X-GD-Signature"]))
        assert g.nav.mission is not None and g.nav.mission.kind == "investigate"
        assert _wait(lambda: inv.arrived_at is not None, 60)
        g.sim_action("intruder")
        assert _wait(lambda: inv.outcome == "confirmed", 30)
        assert _wait(lambda: any(e["kind"] == "intruder_confirmed" for e in g.store.events(30)), 15)
    finally:
        g.stop()
    # helper data persisted: same data dir -> same identity after a "reboot"
    g2 = Guardian(cfg, {}, real_hardware=False)
    try:
        assert g2.identity.device_id() == g.identity.device_id()
    finally:
        g2.stop()


def test_world_obstacle_blocks_and_is_seen():
    w = SimWorld(SimMotors())
    from guardian_drive.hardware.autonomy_sensors import WorldDistance
    before = WorldDistance(w).read_cm()
    assert w.toggle_obstacle()
    assert WorldDistance(w).read_cm() < 40 < before
    p = w.pose
    assert w.collides(p.x + 0.45 * math.cos(p.theta), p.y + 0.45 * math.sin(p.theta))
    assert not w.toggle_obstacle() and WorldDistance(w).read_cm() == before
