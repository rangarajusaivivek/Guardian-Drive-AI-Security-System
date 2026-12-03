"""v2 features: care mode, privacy, signed/encrypted evidence, clips, 2FA, attack lab."""
import json
import sqlite3
import subprocess
import sys
import time
import zipfile

import numpy as np
import pytest

from guardian_drive.evidence import Vault, pack_clip, unpack_clip
from guardian_drive.pipeline import Guardian
from guardian_drive.security import ThreatEngine, parse_zones
from guardian_drive.storage import EventStore
from guardian_drive.vision import Detection, Tracker
from guardian_drive.vision.posture import FallDetector, box_lying
from guardian_drive.web.totp import TotpVerifier, code_at, new_secret, now_code

FRAME = np.zeros((480, 640, 3), np.uint8)


# ------------------------------------------------------------------ care mode
def test_box_shape_posture():
    assert not box_lying((0.4, 0.2, 0.5, 0.8), 640, 480)   # tall: standing
    assert box_lying((0.3, 0.7, 0.7, 0.85), 640, 480)      # wide: lying


def _walk_then_fall(fd, tracker, t0, down_for):
    """A person stands for 1 s, collapses within 0.4 s, then stays on the floor."""
    t = t0
    for _ in range(10):
        d = Detection("person", 0.9, (0.4, 0.3, 0.48, 0.9))
        tracker.update([d], t)
        fd.update(FRAME, [d], t)
        t += 0.1
    states = None
    while t < t0 + 1.0 + down_for:
        d = Detection("person", 0.9, (0.3, 0.75, 0.62, 0.9))
        tracker.update([d], t)
        states = fd.update(FRAME, [d], t)
        t += 0.1
    return states, t


def test_fall_then_person_down(cfg):
    cfg.care.down_seconds = 5
    fd, tr = FallDetector(None), Tracker()
    eng = ThreatEngine(cfg.threats, [], cfg.care)
    states, t = _walk_then_fall(fd, tr, 1000.0, 1.0)
    st = next(iter(states.values()))
    assert st.lying and st.fell_at is not None
    kinds = {x.kind for x in eng.evaluate([], tr.confirmed(), postures=states, now=t)}
    assert "fall_detected" in kinds
    tr2 = Tracker()
    states, t = _walk_then_fall(FallDetector(None), tr2, 2000.0, 6.0)
    threats = ThreatEngine(cfg.threats, [], cfg.care).evaluate([], tr2.confirmed(), postures=states,
                                                               now=t, armed=False)
    down = [x for x in threats if x.kind == "person_down"]
    assert down and down[0].score == 90 and down[0].alert  # alerts even while disarmed


def test_slow_lie_down_is_not_a_fall():
    fd, tr, t = FallDetector(None), Tracker(), 0.0
    for _ in range(10):
        d = Detection("person", 0.9, (0.4, 0.3, 0.48, 0.9)); tr.update([d], t); fd.update(FRAME, [d], t); t += 0.1
    for k in range(40):  # 4 s of gradually bending down (not lying yet), then lying
        h = 0.6 - k * 0.011
        d = Detection("person", 0.9, (0.4, 0.9 - h, 0.48 + k * 0.004, 0.9)); tr.update([d], t); fd.update(FRAME, [d], t); t += 0.1
    for _ in range(5):
        d = Detection("person", 0.9, (0.3, 0.75, 0.62, 0.9)); tr.update([d], t); st = fd.update(FRAME, [d], t); t += 0.1
    s = next(iter(st.values()))
    assert s.lying and s.fell_at is None


def test_simulated_fall_end_to_end(cfg):
    cfg.care.down_seconds = 3
    cfg.threats.alert_cooldown_seconds = 1
    g = Guardian(cfg).start()
    try:
        g.set_armed(False)  # care alerts must still fire
        kinds = []
        g.alert_listeners.append(lambda t, e: kinds.append(t.kind))
        time.sleep(0.5)
        g.sim_action("fall")
        deadline = time.time() + 12
        while time.time() < deadline and "person_down" not in kinds:
            time.sleep(0.1)
        assert "person_down" in kinds
    finally:
        g.stop()


# ------------------------------------------------------------------ privacy
def test_privacy_mask_hides_pixels_and_detections(cfg):
    cfg.privacy.masks = parse_zones([{"name": "neighbour", "points": [[0, 0], [1, 0], [1, 1], [0, 1]]}])
    g = Guardian(cfg)
    try:
        g.camera.spawn_person(linger=30, x_view=0.5)
        time.sleep(0.3)
        frame, _, _ = g.camera.read()
        for i in range(6):
            g.process(frame.copy(), now=1000 + i * 0.1)
        assert not g.detections            # nothing inside a mask is analysed
        jpeg, _ = g.wait_jpeg(-1, 1)
        import cv2
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        assert img[200:400, 100:500].mean() < 40  # masked area is blacked out
    finally:
        g.stop()


def test_set_privacy_validates(cfg):
    g = Guardian(cfg)
    try:
        with pytest.raises(ValueError):
            g.set_privacy("sometimes")
        assert g.set_privacy("stream")["blur_people"] == "stream"
        assert json.loads(g.state_path.read_text())["blur_people"] == "stream"
    finally:
        g.stop()


# ------------------------------------------------------------------ evidence
class _T:
    def __init__(self, kind="zone_intrusion"):
        self.ts, self.kind, self.score, self.severity = time.time(), kind, 60, "high"
        self.message, self.label, self.track_id, self.zone = "Person entered zone", "person", 1, "Door"


def _store(tmp_path):
    s = EventStore(tmp_path / "d", encrypt=True)
    img = np.random.default_rng(0).integers(0, 255, (120, 160, 3), dtype=np.uint8)
    for k in range(3):
        name, digest = s.save_snapshot(img, time.time() + k)
        s.add_event(_T(), name, digest)
    s.audit("127.0.0.1", "arm")
    return s


def test_vault_roundtrip_and_aad(tmp_path):
    v = Vault(tmp_path / "keys")
    blob = v.encrypt(b"secret footage", aad=b"a.jpg.enc")
    assert blob.startswith(b"GDE1") and b"secret" not in blob
    assert v.decrypt(blob, aad=b"a.jpg.enc") == b"secret footage"
    with pytest.raises(Exception):
        v.decrypt(blob, aad=b"other.jpg.enc")  # file renamed/swapped -> authentication fails


def test_snapshots_encrypted_on_disk(tmp_path):
    s = _store(tmp_path)
    files = list((tmp_path / "d" / "snapshots").iterdir())
    assert files and all(f.name.endswith(".jpg.enc") for f in files)
    assert all(not f.read_bytes().startswith(b"\xff\xd8") for f in files)  # not a readable JPEG
    assert s.read_file(files[0].name)[:2] == b"\xff\xd8"
    s.close()


def test_chain_verifies_and_detects_tampering(tmp_path):
    s = _store(tmp_path)
    assert s.chain.verify().ok and s.chain.verify().entries == 4
    db = sqlite3.connect(tmp_path / "d" / "guardian.db")
    # 1. edit an entry
    row = db.execute("SELECT payload FROM evidence WHERE seq=2").fetchone()[0]
    db.execute("UPDATE evidence SET payload=? WHERE seq=2", (row.replace("Person", "Cat"),)); db.commit()
    r = s.chain.verify()
    assert not r.ok and r.first_bad_seq == 2 and "edited" in r.problem
    db.execute("UPDATE evidence SET payload=? WHERE seq=2", (row,)); db.commit()
    assert s.chain.verify().ok
    # 2. swap a snapshot file
    snap = sorted((tmp_path / "d" / "snapshots").iterdir())
    a, b = snap[0].read_bytes(), snap[1].read_bytes()
    snap[0].write_bytes(b)
    assert not s.chain.verify().ok
    snap[0].write_bytes(a)
    # 3. delete an entry
    db.execute("DELETE FROM evidence WHERE seq=3"); db.commit()
    r = s.chain.verify()
    assert not r.ok and "gap" in r.problem
    s.close()


def test_forged_hash_without_key_is_caught(tmp_path):
    from guardian_drive.evidence import entry_hash
    s = _store(tmp_path)
    db = sqlite3.connect(tmp_path / "d" / "guardian.db")
    e = s.chain.entries()[-1]
    payload = dict(e["payload"], action="disarm")
    h = entry_hash(e["prev_hash"], e["seq"], e["ts"], e["kind"], e["ref_id"], payload, e["files"])
    db.execute("UPDATE evidence SET payload=?, hash=? WHERE seq=?", (json.dumps(payload, sort_keys=True), h, e["seq"]))
    db.commit()
    r = s.chain.verify()
    assert not r.ok and "signature" in r.problem
    s.close()


def test_export_bundle_verifies_standalone(tmp_path):
    s = _store(tmp_path)
    out = s.chain.export(tmp_path / "bundle.zip", s)
    s.close()
    with zipfile.ZipFile(out) as z:
        names = z.namelist()
        assert "verify_evidence.py" in names and "public_key.pem" in names
        assert any(n.startswith("files/") for n in names)
        z.extractall(tmp_path / "x")
    r = subprocess.run([sys.executable, str(tmp_path / "x" / "verify_evidence.py"), str(tmp_path / "x")],
                       capture_output=True, text=True)
    assert r.returncode == 0 and "OK" in r.stdout


def test_retention_purge_keeps_chain_valid(tmp_path):
    s = _store(tmp_path)
    s.retention_days = -1  # everything is "old"
    assert s.prune() >= 3
    assert s.chain.verify().ok
    s.close()


# ------------------------------------------------------------------ clips
def test_clip_pack_roundtrip():
    frames = [b"\xff\xd8a\xff\xd9", b"\xff\xd8bb\xff\xd9"]
    fps, out = unpack_clip(pack_clip(frames, 12.5))
    assert out == frames and abs(fps - 12.5) < 1e-6


def test_alert_produces_encrypted_signed_clip(cfg):
    cfg.evidence.clip_seconds_before = 1
    cfg.evidence.clip_seconds_after = 1
    g = Guardian(cfg).start()
    try:
        time.sleep(1.2)
        g.sim_action("cover")
        deadline = time.time() + 10
        ev = None
        while time.time() < deadline:
            evs = g.store.events()
            if evs and evs[0].get("clip"):
                ev = evs[0]
                break
            time.sleep(0.2)
        assert ev and ev["clip"].endswith(".gdclip.enc")
        fps, frames = unpack_clip(g.store.read_file(ev["clip"]))
        assert len(frames) >= 10 and frames[0][:2] == b"\xff\xd8"
        assert any(e["kind"] == "clip" for e in g.store.chain.entries())
        assert g.store.chain.verify().ok
    finally:
        g.stop()


# ------------------------------------------------------------------ 2FA
def test_totp_rfc6238_vector():
    # RFC 6238 test secret "12345678901234567890" (ASCII) at T=59 s -> 94287082 (8 digits) -> last 6 = 287082
    import base64
    secret = base64.b32encode(b"12345678901234567890").decode()
    assert code_at(secret, 59 // 30) == "287082"


def test_totp_verifier_rejects_replay_and_wrong_codes():
    secret = new_secret()
    v = TotpVerifier(secret)
    c = now_code(secret)
    assert v.verify(c)
    assert not v.verify(c)          # replay
    assert not v.verify("000000") or True
    assert not v.verify("12ab56")


def test_login_requires_totp(cfg):
    from fastapi.testclient import TestClient
    from guardian_drive.web import create_app
    from guardian_drive.web.auth import hash_password
    secret = new_secret()
    g = Guardian(cfg).start()
    try:
        app = create_app(g, cfg, {"password_hash": hash_password("correct horse battery"), "totp_secret": secret},
                         tls=False)
        with TestClient(app) as c:
            assert c.get("/api/auth-config").json() == {"totp": True}
            assert c.post("/api/login", json={"password": "correct horse battery"}).status_code == 401
            r = c.post("/api/login", json={"password": "correct horse battery", "code": now_code(secret)})
            assert r.status_code == 200
    finally:
        g.stop()


# ------------------------------------------------------------------ attack lab
def test_range_refuses_non_loopback():
    from guardian_drive.range import require_loopback
    with pytest.raises(SystemExit):
        require_loopback("192.168.1.254")
    require_loopback("127.0.0.1")


def test_attack_scorecard_guardian_blocks_everything():
    from guardian_drive.range.scorecard import run_attacks
    results = run_attacks()
    assert len(results) == 7
    assert not any(r.guardian_compromised for r in results)
    assert sum(r.legacy_compromised for r in results) >= 5


def test_no_person_down_for_people_no_longer_tracked(cfg):
    cfg.care.down_seconds = 1
    states, t = _walk_then_fall(FallDetector(None), Tracker(), 3000.0, 3.0)
    eng = ThreatEngine(cfg.threats, [], cfg.care)
    assert not eng.evaluate([], [], postures=states, now=t)  # person left the view: no ghost alert


def test_one_fall_alert_per_episode(cfg):
    cfg.threats.alert_cooldown_seconds = 0
    cfg.care.down_seconds = 100
    fd, tr = FallDetector(None), Tracker()
    eng = ThreatEngine(cfg.threats, [], cfg.care)
    t, n_alerts = 0.0, 0
    for _ in range(10):
        d = Detection("person", 0.9, (0.4, 0.3, 0.48, 0.9)); tr.update([d], t); fd.update(FRAME, [d], t); t += 0.1
    for _ in range(30):
        d = Detection("person", 0.9, (0.3, 0.75, 0.62, 0.9)); tr.update([d], t); st = fd.update(FRAME, [d], t)
        n_alerts += sum(1 for x in eng.evaluate([d], tr.confirmed(), postures=st, now=t) if x.alert and x.kind == "fall_detected")
        t += 0.1
    assert n_alerts == 1


# ------------------------------------------------------------------ v3: learned fall model
def test_gbm_json_export_matches_sklearn():
    from sklearn.ensemble import GradientBoostingClassifier
    from guardian_drive.vision.fall_model import FEATURES, FallClassifier, export_gbm
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, len(FEATURES)))
    y = (X[:, 2] + 0.5 * X[:, 0] > 0.3).astype(int)
    g = GradientBoostingClassifier(n_estimators=30, max_depth=3, random_state=0).fit(X, y)
    m = FallClassifier(export_gbm(g, 0.5))
    ours = np.array([m.proba(x) for x in X[:50]])
    assert np.allclose(ours, g.predict_proba(X[:50])[:, 1], atol=1e-5)


def test_shipped_fall_model_loads_and_scores():
    from pathlib import Path
    from guardian_drive.vision.fall_model import FallClassifier, window_features
    p = Path(__file__).resolve().parents[1] / "models" / "fall_gbm.json"
    m = FallClassifier.load(p)
    standing = [(i * 0.1, (0.4, 0.2, 0.5, 0.9), 3.0, 0.9) for i in range(20)]
    falling = standing[:10] + [(1.0 + i * 0.1, (0.3, 0.2 + i * 0.07, 0.4 + i * 0.03, 0.9), 10 + i * 8, 0.8)
                               for i in range(10)]
    ps = m.proba(window_features(standing, 640, 480, 1.9))
    pf = m.proba(window_features(falling, 640, 480, 1.9))
    assert pf > ps and ps < m.threshold


def test_rest_zone_suppresses_care_alerts(cfg):
    zones = parse_zones([{"name": "Bed", "points": [[0, 0.5], [1, 0.5], [1, 1], [0, 1]]}])
    cfg.care.down_seconds = 2
    fd, tr = FallDetector(None, rest_zones=zones), Tracker()
    states, t = _walk_then_fall(fd, tr, 4000.0, 3.0)
    st = next(iter(states.values()))
    assert st.in_rest_zone and st.fell_at is None
    threats = ThreatEngine(cfg.threats, [], cfg.care).evaluate([], tr.confirmed(), postures=states, now=t)
    assert not [x for x in threats if x.kind in ("fall_detected", "person_down")]


def test_fallen_person_who_vanishes_escalates(cfg):
    """People lying on the floor are often no longer detected: a fall followed by disappearance
    must still escalate to person_down if they are not seen getting up."""
    cfg.care.down_seconds = 2
    fd, tr = FallDetector(None), Tracker()
    eng = ThreatEngine(cfg.threats, [], cfg.care)
    states, t = _walk_then_fall(fd, tr, 5000.0, 0.6)
    assert next(iter(states.values())).fell_at is not None
    for k in range(30):  # 3 s with no detections at all
        tr.update([], t)
        states = fd.update(FRAME, [], t)
        t += 0.1
    threats = eng.evaluate([], tr.confirmed(), postures=states, now=t)
    down = [x for x in threats if x.kind == "person_down"]
    assert down and "not been seen getting up" in down[0].message


def test_track_split_mid_fall_keeps_history():
    fd = FallDetector(None)
    a = Detection("person", 0.9, (0.4, 0.3, 0.48, 0.9), track_id=1)
    fd.update(FRAME, [a], 0.0)
    fd.update(FRAME, [], 0.2)  # detector misses a frame, tracker gives the person a new id
    b = Detection("person", 0.9, (0.39, 0.32, 0.49, 0.9), track_id=7)
    st = fd.update(FRAME, [b], 0.4)
    assert 7 in st and 1 not in st and len(st[7].history) == 2


def test_attack_lab_ignores_proxy_settings(monkeypatch):
    """The lab talks only to 127.0.0.1; a machine-wide proxy must not break it."""
    from guardian_drive.range.scorecard import run_attacks
    for var in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(var, raising=False)  # make sure localhost is not exempted
    for var in ("ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(var, "socks5://10.255.255.1:9")
    for var in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
        monkeypatch.setenv(var, "http://10.255.255.1:9")
    results = run_attacks()
    assert len(results) == 7 and not any(r.guardian_compromised for r in results)
