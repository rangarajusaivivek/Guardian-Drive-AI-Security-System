import time

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from guardian_drive.pipeline import Guardian
from guardian_drive.web import create_app
from guardian_drive.web.auth import LoginLimiter, SessionStore, hash_password, verify_password

PASSWORD = "correct horse battery"


@pytest.fixture
def guardian(cfg):
    g = Guardian(cfg).start()
    yield g
    g.stop()


@pytest.fixture
def client(guardian, cfg):
    cfg.web.max_login_attempts = 3
    secrets = {"password_hash": hash_password(PASSWORD)}
    app = create_app(guardian, cfg, secrets, tls=False)
    with TestClient(app, base_url="http://testserver") as c:
        yield c


def login(client, pw=PASSWORD):
    r = client.post("/api/login", json={"password": pw})
    return r, (r.json().get("csrf") if r.status_code == 200 else None)


# ------------------------------------------------------------------ auth primitives
def test_password_hashing():
    h = hash_password(PASSWORD)
    assert h.startswith("scrypt$") and PASSWORD not in h
    assert verify_password(PASSWORD, h)
    assert not verify_password("wrong password", h)
    assert hash_password(PASSWORD) != h  # salted
    with pytest.raises(ValueError):
        hash_password("short")


def test_session_store_expiry():
    s = SessionStore(ttl_hours=0.0001)
    token, _ = s.create("1.2.3.4")
    assert s.get(token)
    time.sleep(0.5)
    assert s.get(token) is None


def test_login_limiter():
    lim = LoginLimiter(max_attempts=2, lockout_minutes=1)
    lim.failure("ip")
    assert lim.locked_for("ip") == 0
    lim.failure("ip")
    assert lim.locked_for("ip") > 0
    assert lim.locked_for("other") == 0


# ------------------------------------------------------------------ HTTP API
def test_everything_requires_login(client):
    for path in ["/api/status", "/api/events", "/api/zones", "/api/stream.mjpg", "/api/audit"]:
        assert client.get(path).status_code == 401, path
    r = client.get("/", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/login"
    assert client.get("/healthz").status_code == 200


def test_login_sets_hardened_cookie_and_headers(client):
    r, csrf = login(client)
    assert r.status_code == 200 and csrf
    cookie = r.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=strict" in cookie
    assert "default-src 'self'" in r.headers["content-security-policy"]
    assert r.headers["x-frame-options"] == "DENY"
    assert client.get("/api/status").json()["hardware"] == "simulated"


def test_brute_force_lockout(client):
    for _ in range(3):
        assert login(client, "wrong-password")[0].status_code == 401
    assert login(client)[0].status_code == 429  # even the right password is refused while locked


def test_state_changes_require_csrf(client):
    _, csrf = login(client)
    assert client.post("/api/mode", json={"armed": False}).status_code == 403
    assert client.post("/api/mode", json={"armed": False}, headers={"X-CSRF-Token": "nope"}).status_code == 403
    r = client.post("/api/mode", json={"armed": False}, headers={"X-CSRF-Token": csrf})
    assert r.status_code == 200 and r.json()["armed"] is False


def test_zone_update_and_validation(client, guardian):
    _, csrf = login(client)
    h = {"X-CSRF-Token": csrf}
    bad = client.put("/api/zones", json={"zones": [{"name": "x", "points": [[0, 0], [5, 5], [1, 0]]}]}, headers=h)
    assert bad.status_code == 400
    ok = client.put("/api/zones", json={"zones": [{"name": "Porch", "points": [[0, 0], [1, 0], [1, 1]]}]}, headers=h)
    assert ok.status_code == 200
    assert guardian.engine.zones[0].name == "Porch"
    assert client.get("/api/zones").json()["zones"][0]["name"] == "Porch"


def test_estop_and_audit_log(client, guardian):
    _, csrf = login(client)
    h = {"X-CSRF-Token": csrf}
    assert client.post("/api/estop", json={"engage": True}, headers=h).json()["estop"] is True
    assert client.post("/api/estop", json={"engage": False}, headers=h).json()["estop"] is False
    actions = [a["action"] for a in client.get("/api/audit").json()["audit"]]
    assert {"login", "estop_engaged", "estop_released"} <= set(actions)


def test_logout_revokes_session(client):
    _, csrf = login(client)
    assert client.post("/api/logout", json={}, headers={"X-CSRF-Token": csrf}).status_code == 200
    assert client.get("/api/status").status_code == 401


def test_snapshot_and_events_flow(client, guardian):
    login(client)
    time.sleep(0.5)
    r = client.get("/api/snapshot.jpg")
    assert r.status_code == 200 and r.content[:2] == b"\xff\xd8"
    guardian.sim_action("cover")
    deadline = time.time() + 6
    events = []
    while time.time() < deadline and not events:
        time.sleep(0.3)
        events = client.get("/api/events").json()["events"]
    assert events and events[0]["kind"] == "camera_tamper"
    snap = client.get(f"/api/events/{events[0]['id']}/snapshot")
    assert snap.status_code == 200 and snap.content[:2] == b"\xff\xd8"


# ------------------------------------------------------------------ WebSocket
def test_websocket_rejects_cross_origin(client):
    login(client)
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws", headers={"origin": "http://evil.example"}) as ws:
            ws.receive_json()


def test_websocket_rejects_anonymous(client):
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws", headers={"origin": "http://testserver"}) as ws:
            ws.receive_json()


def test_websocket_drive_and_stop_on_disconnect(client, guardian):
    login(client)
    with client.websocket_connect("/ws", headers={"origin": "http://testserver"}) as ws:
        assert ws.receive_json()["type"] == "telemetry"
        ws.send_json({"type": "drive", "left": 1, "right": 1})
        ws.send_json({"type": "ping", "t": 1})
        while ws.receive_json()["type"] != "pong":
            pass
        assert guardian.motors.state[0] == pytest.approx(guardian.cfg.drive.max_speed)
    time.sleep(0.2)
    assert guardian.motors.state == (0.0, 0.0)  # driver left -> robot stops


def test_v3_nav_and_map_endpoints(client):
    assert client.get("/api/nav").status_code == 401
    _, csrf = login(client)
    h = {"X-CSRF-Token": csrf}
    nav = client.get("/api/nav").json()
    assert "kitchen" in nav["places"] and len(nav["pose"]) == 3
    assert client.get("/api/map.png").content[:4] == b"\x89PNG"
    assert client.get("/api/map.json").json()["resolution"] == 0.05
    assert client.post("/api/mission", json={"kind": "goto", "place": "kitchen"}).status_code == 403
    assert client.post("/api/mission", json={"kind": "goto", "place": "attic"}, headers=h).status_code == 400
    r = client.post("/api/mission", json={"kind": "goto", "place": "kitchen"}, headers=h)
    assert r.status_code == 200 and r.json()["mission"]["kind"] == "goto"
    assert client.post("/api/mission", json={"kind": "cancel"}, headers=h).json()["mission"] is None
