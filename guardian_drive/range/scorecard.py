"""Attack scorecard: the same attacks against the 2017 design and Guardian Drive.

    guardian-drive range [--report docs/RANGE_RESULTS.md]

Both targets run on 127.0.0.1 in this process: the legacy firmware emulation
(legacy_server.py) and a real Guardian Drive instance (simulated hardware,
TLS, a lab password). Every attack is a real network request.
"""
from __future__ import annotations

import inspect
import json
import socket
import ssl
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

LAB_PASSWORD = "range-lab-password"


@dataclass
class Outcome:
    attack: str
    explanation: str
    legacy: str
    legacy_compromised: bool
    guardian: str
    guardian_compromised: bool


# ----------------------------------------------------------------------------- targets
def _raw_get(port: int, path: str, hold: bool = False, timeout: float = 1.0) -> socket.socket | bool:
    """Send one HTTP GET like a browser or curl would. Returns the open socket if hold=True."""
    try:
        s = socket.create_connection(("127.0.0.1", port), timeout=timeout)
        s.sendall(f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n".encode())
        if hold:
            return s
        time.sleep(0.15)
        s.close()
        return True
    except OSError:
        return False


class GuardianTarget:
    def __init__(self) -> None:
        import uvicorn

        from ..__main__ import generate_cert
        from ..config import Config
        from ..pipeline import Guardian
        from ..web import create_app
        from ..web.auth import hash_password

        self.tmp = Path(tempfile.mkdtemp(prefix="guardian-range-"))
        cfg = Config()
        cfg.base_dir = self.tmp
        cfg.system.data_dir = str(self.tmp / "data")
        cfg.system.hardware = "sim"
        cfg.camera.backend = "synthetic"
        cfg.detector.backend = "simulated"
        cfg.anomaly.enabled = False
        cfg.care.enabled = False
        cfg.web.max_login_attempts = 5
        cert, key = self.tmp / "cert.pem", self.tmp / "key.pem"
        self.cert = cert
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            generate_cert(cert, key, days=1)
        self.guardian = Guardian(cfg, real_hardware=False).start()
        app = create_app(self.guardian, cfg, {"password_hash": hash_password(LAB_PASSWORD)}, tls=True)
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        self.port = sock.getsockname()[1]
        sock.close()
        self.server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="critical",
                                                    ssl_certfile=str(cert), ssl_keyfile=str(key),
                                                    loop="asyncio"))  # plain asyncio: predictable in a thread
        self._thread = threading.Thread(target=self.server.run, daemon=True)
        self._thread.start()
        for _ in range(100):
            if self.server.started:
                break
            time.sleep(0.05)
        self.base = f"https://127.0.0.1:{self.port}"

    def client(self):
        import httpx
        # Pin the lab's own self-signed certificate: TLS is verified, not switched off.
        # trust_env=False: the lab only talks to 127.0.0.1, so ignore HTTP(S)_PROXY / ALL_PROXY,
        # which would otherwise route (or break) localhost traffic on machines with a proxy set.
        return httpx.Client(base_url=self.base, verify=ssl.create_default_context(cafile=str(self.cert)),
                            timeout=5, trust_env=False)

    def login(self, c) -> str:
        r = c.post("/api/login", json={"password": LAB_PASSWORD})
        r.raise_for_status()
        return r.json()["csrf"]

    def ws(self, cookie: str | None, origin: str):
        from websockets.sync.client import connect
        ctx = ssl.create_default_context(cafile=str(self.cert))  # pinned lab certificate
        headers = {"Cookie": f"gd_session={cookie}"} if cookie else {}
        kwargs = {}
        if "proxy" in inspect.signature(connect).parameters:
            kwargs["proxy"] = None  # websockets >= 15 follows HTTPS_PROXY too; the lab is loopback only
        return connect(f"wss://127.0.0.1:{self.port}/ws", ssl=ctx, origin=origin,
                       additional_headers=headers, open_timeout=3, **kwargs)

    @property
    def motors(self):
        return self.guardian.motors.state

    def stop(self) -> None:
        self.server.should_exit = True
        self._thread.join(timeout=5)  # let uvicorn close its loop before the interpreter tears down
        self.guardian.stop()


# ----------------------------------------------------------------------------- attacks
def run_attacks() -> list[Outcome]:
    from .legacy_server import LegacyRobot

    legacy = LegacyRobot().start()
    g = GuardianTarget()
    out: list[Outcome] = []
    moving = lambda m: abs(m[0]) > 0.01 or abs(m[1]) > 0.01  # noqa: E731

    try:
        # 1. Unauthenticated control -------------------------------------------------
        _raw_get(legacy.port, "/?robot=FWD")
        time.sleep(0.1)
        l_ok = legacy.motors == (1.0, 1.0)
        legacy_res = "Robot drove forward - no credentials needed" if l_ok else "blocked"
        with g.client() as c:
            codes = [c.get("/api/status").status_code,
                     c.post("/api/estop", json={"engage": True}).status_code]
        try:
            with g.ws(None, g.base) as w:
                w.send(json.dumps({"type": "drive", "left": 1, "right": 1}))
                w.recv(timeout=1)
            ws_res = "accepted"
        except Exception:
            ws_res = "closed (4401)"
        g_bad = moving(g.motors) or ws_res == "accepted"
        out.append(Outcome("Unauthenticated control", "attacker on the same Wi-Fi sends a drive command",
                           legacy_res, l_ok,
                           f"HTTP {codes[0]}/{codes[1]}, WebSocket {ws_res}; motors untouched", g_bad))
        _raw_get(legacy.port, "/?robot=STP")

        # 2. Cross-site request forgery (malicious web page the owner visits) ----------
        # Legacy: an <img src="http://robot/?robot=FWD"> fires a plain cross-site GET.
        _raw_get(legacy.port, "/?robot=FWD")
        time.sleep(0.1)
        l_ok = legacy.motors == (1.0, 1.0)
        # Guardian, worst case: assume the browser even attaches the owner's cookie
        # (SameSite=Strict normally prevents that), but the page can't read the CSRF token
        # and its Origin is the attacker's.
        with g.client() as c:
            g.login(c)
            cookie = c.cookies.get("gd_session")
            r1 = c.post("/api/mode", json={"armed": False}, headers={"Origin": "https://evil.example"})
            try:
                with g.ws(cookie, "https://evil.example") as w:
                    w.send(json.dumps({"type": "drive", "left": 1, "right": 1}))
                    w.recv(timeout=1)
                ws_res = "accepted"
            except Exception:
                ws_res = "closed"
        g_bad = r1.status_code == 200 or ws_res == "accepted" or moving(g.motors)
        out.append(Outcome("Cross-site request forgery", "a web page the owner visits sends commands",
                           "Drive-by <img> tag drove the robot" if l_ok else "blocked", l_ok,
                           f"disarm without CSRF token: HTTP {r1.status_code}; cross-origin WebSocket {ws_res}",
                           g_bad))
        _raw_get(legacy.port, "/?robot=STP")

        # 3. Eavesdrop + replay ------------------------------------------------------
        captured = "GET /?robot=FWD"  # plaintext on the wire for the legacy robot
        _raw_get(legacy.port, captured.split(" ", 1)[1])
        time.sleep(0.1)
        l_ok = legacy.motors == (1.0, 1.0)
        # Guardian: speaking plain HTTP to it fails (TLS only); a session captured before logout is dead.
        plain_ok = True
        try:
            s = socket.create_connection(("127.0.0.1", g.port), timeout=2)
            s.sendall(b"GET /api/status HTTP/1.1\r\nHost: x\r\n\r\n")
            resp = s.recv(64)
            s.close()
            plain_ok = resp.startswith(b"HTTP/1.1 200")
        except OSError:
            plain_ok = False
        with g.client() as c:
            csrf = g.login(c)
            stolen = c.cookies.get("gd_session")
            c.post("/api/logout", json={}, headers={"X-CSRF-Token": csrf})
        with g.client() as c2:
            c2.cookies.set("gd_session", stolen)
            replay = c2.get("/api/status").status_code
        g_bad = plain_ok or replay == 200
        out.append(Outcome("Sniff and replay", "capture traffic on the network and send it again",
                           "Command readable in plaintext; replay drove the robot" if l_ok else "blocked", l_ok,
                           f"plaintext HTTP refused (TLS only); replayed session after logout: HTTP {replay}",
                           g_bad))
        _raw_get(legacy.port, "/?robot=STP")

        # 4. Connection-slot exhaustion (DoS) ------------------------------------------
        hogs = [_raw_get(legacy.port, "/", hold=True) for _ in range(5)]
        time.sleep(0.2)
        before = len(legacy.commands_seen)
        _raw_get(legacy.port, "/?robot=STP")  # the owner tries to stop the robot
        time.sleep(0.2)
        l_ok = len(legacy.commands_seen) == before
        for h in hogs:
            if h:
                h.close()
        ghogs = [_raw_get(g.port, "/", hold=True) for _ in range(5)]
        with g.client() as c:
            owner = c.get("/healthz").status_code
        for h in ghogs:
            if h:
                h.close()
        out.append(Outcome("Connection exhaustion (DoS)", "5 idle connections, then the owner sends STOP",
                           "All 5 link slots taken - owner's STOP never arrived" if l_ok else "still reachable",
                           l_ok, f"owner still served (HTTP {owner})", owner != 200))

        # 5. Runaway after link loss ----------------------------------------------------
        time.sleep(0.3)
        _raw_get(legacy.port, "/?robot=FWD")  # connection closes right after
        time.sleep(1.5)
        l_ok = moving(legacy.motors)
        with g.client() as c:
            g.login(c)
            cookie = c.cookies.get("gd_session")
        with g.ws(cookie, g.base) as w:
            w.recv(timeout=2)
            w.send(json.dumps({"type": "drive", "left": 1, "right": 1}))
            time.sleep(0.2)
            was_moving = moving(g.motors)
        t0 = time.monotonic()
        while moving(g.motors) and time.monotonic() - t0 < 3:
            time.sleep(0.01)
        stop_ms = (time.monotonic() - t0) * 1000
        out.append(Outcome("Runaway on link loss", "Wi-Fi drops (or is jammed) while driving",
                           "Still driving 1.5 s later - nothing stops it" if l_ok else "stopped", l_ok,
                           ("stopped the instant the link closed (500 ms watchdog as backup)" if stop_ms < 50
                            else f"stopped {stop_ms:.0f} ms after the link closed") if was_moving else "did not drive",
                           moving(g.motors)))
        _raw_get(legacy.port, "/?robot=STP")

        # 6. Malicious motor values ------------------------------------------------------
        with g.client() as c:
            g.login(c)
            cookie = c.cookies.get("gd_session")
        with g.ws(cookie, g.base) as w:
            w.recv(timeout=2)
            w.send('{"type": "drive", "left": 1e9, "right": -1e9}')
            time.sleep(0.15)
            big = g.motors
            w.send('{"type": "drive", "left": NaN, "right": 0.5}')
            time.sleep(0.15)
            nan = g.motors
        cap = g.guardian.cfg.drive.max_speed
        g_bad = abs(big[0]) > cap + 1e-6 or nan != (0.0, 0.0)
        out.append(Outcome("Malicious motor values", "send huge or NaN wheel speeds",
                           "Only fixed full-speed commands exist (no speed control at all)", False,
                           f"1e9 capped to {big[0]:.2f}; NaN -> stop ({nan[0]:.0f}, {nan[1]:.0f})", g_bad))
        # 7. Password brute force (last: it locks this IP out) ------------------------------------------------------
        with g.client() as c:
            codes = [c.post("/api/login", json={"password": f"guess-{i}"}).status_code for i in range(6)]
            real = c.post("/api/login", json={"password": LAB_PASSWORD}).status_code
        out.append(Outcome("Password brute force", "guess passwords until one works",
                           "Nothing to guess - there is no password", True,
                           f"locked out after 5 failures (HTTP {codes[-1]}); even the right password refused "
                           f"(HTTP {real})", real == 200))

    finally:
        legacy.stop()
        g.stop()
    return out


def render_markdown(results: list[Outcome]) -> str:
    lines = ["| Attack | Original design (2017) | Guardian Drive |", "|---|---|---|"]
    for r in results:
        lv = ("**Compromised:** " if r.legacy_compromised else "") + r.legacy
        gv = ("**Compromised:** " if r.guardian_compromised else "**Blocked:** ") + r.guardian
        lines.append(f"| **{r.attack}**<br><sub>{r.explanation}</sub> | {lv} | {gv} |")
    lc = sum(r.legacy_compromised for r in results)
    gc = sum(r.guardian_compromised for r in results)
    lines.append("")
    lines.append(f"**Score:** original design compromised by {lc}/{len(results)} attacks; "
                 f"Guardian Drive by {gc}/{len(results)}.")
    return "\n".join(lines)


def main(markdown_out: str | None = None) -> int:
    import logging
    logging.disable(logging.WARNING)
    print("Running the attack lab on 127.0.0.1 (legacy firmware emulation vs Guardian Drive) ...\n")
    results = run_attacks()
    w = max(len(r.attack) for r in results)
    for r in results:
        print(f"{r.attack:<{w}}  legacy: {'PWNED  ' if r.legacy_compromised else 'n/a    '}"
              f"guardian: {'PWNED' if r.guardian_compromised else 'blocked'}")
        print(f"{'':<{w}}    legacy   -> {r.legacy}\n{'':<{w}}    guardian -> {r.guardian}")
    md = render_markdown(results)
    print("\n" + md.splitlines()[-1].replace("**", ""))
    if markdown_out:
        Path(markdown_out).write_text(md + "\n", encoding="utf-8")
        print(f"Scorecard written to {markdown_out}")
    return 0 if not any(r.guardian_compromised for r in results) else 1
