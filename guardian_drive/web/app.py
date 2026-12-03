"""Web API, live stream and WebSocket control channel.

Security model (compare with the original project, which accepted
unauthenticated GET /?robot=FWD from anyone on the network):
  * Every route except /login, /api/login and /healthz requires a session.
  * Session cookie: HttpOnly, SameSite=Strict, Secure when served over TLS.
  * State-changing HTTP requests need the session's CSRF token in X-CSRF-Token.
  * WebSocket upgrades must carry a valid session AND a same-origin Origin
    header (blocks cross-site WebSocket hijacking).
  * Login brute-force lockout per client IP; constant-time password check.
  * Strict security headers (CSP, frame denial, no-sniff, no referrer, HSTS on TLS).
  * Driver lock: one client drives at a time; others watch.
  * Audit log of logins, mode changes, zone edits, e-stops and patrols.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from pathlib import Path
from urllib.parse import urlparse

from fastapi import Depends, FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .. import __version__
from .auth import LoginLimiter, SessionStore, verify_password
from .totp import TotpVerifier

log = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"
COOKIE = "gd_session"
MAX_STREAMS = 4
DRIVER_LOCK_SECONDS = 2.0


def create_app(guardian, cfg, secrets: dict, *, tls: bool) -> FastAPI:
    app = FastAPI(title="Guardian Drive", version=__version__, docs_url=None, redoc_url=None, openapi_url=None)
    sessions = SessionStore(cfg.web.session_hours)
    limiter = LoginLimiter(cfg.web.max_login_attempts, cfg.web.lockout_minutes)
    state = {"streams": 0, "driver": None, "driver_ts": 0.0}
    totp = TotpVerifier(secrets["totp_secret"]) if secrets.get("totp_secret") else None
    app.state.sessions = sessions
    app.state.guardian = guardian

    # ------------------------------------------------------------------ middleware
    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response: Response = await call_next(request)
        h = response.headers
        h["X-Content-Type-Options"] = "nosniff"
        h["X-Frame-Options"] = "DENY"
        h["Referrer-Policy"] = "no-referrer"
        h["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        h["Cross-Origin-Opener-Policy"] = "same-origin"
        host = request.headers.get("host", "")
        h["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' data: blob:; style-src 'self'; script-src 'self'; "
            f"connect-src 'self' wss://{host} ws://{host}; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
        if tls:
            h["Strict-Transport-Security"] = "max-age=31536000"
        if request.url.path.startswith("/api/"):
            h.setdefault("Cache-Control", "no-store")
        return response

    # ------------------------------------------------------------------ helpers
    def client_ip(request: Request) -> str:
        return request.client.host if request.client else "unknown"

    def current_session(request: Request):
        sess = sessions.get(request.cookies.get(COOKIE))
        if sess is None:
            raise HTTPException(401, "Not authenticated")
        return sess

    def csrf_session(request: Request, sess=Depends(current_session)):
        import hmac
        token = request.headers.get("x-csrf-token", "")
        if not hmac.compare_digest(token, sess.csrf):
            raise HTTPException(403, "CSRF token missing or invalid")
        return sess

    def audit(request_or_ip, action: str, detail=None) -> None:
        ip = request_or_ip if isinstance(request_or_ip, str) else client_ip(request_or_ip)
        guardian.store.audit(ip, action, detail)

    async def json_body(request: Request, max_bytes: int = 16384) -> dict:
        body = await request.body()
        if len(body) > max_bytes:
            raise HTTPException(413, "Body too large")
        try:
            data = json.loads(body or b"{}")
        except ValueError:
            raise HTTPException(400, "Invalid JSON")
        if not isinstance(data, dict):
            raise HTTPException(400, "Expected a JSON object")
        return data

    # ------------------------------------------------------------------ pages
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    async def index(request: Request):
        if sessions.get(request.cookies.get(COOKIE)) is None:
            return RedirectResponse("/login", status_code=303)
        return FileResponse(STATIC / "index.html")

    @app.get("/login", include_in_schema=False)
    async def login_page():
        return FileResponse(STATIC / "login.html")

    @app.get("/api/auth-config")
    async def auth_config():
        # Public: tells the login page whether to show the 2FA field. Reveals nothing else.
        return {"totp": totp is not None}

    @app.get("/healthz")
    async def healthz():
        return {"ok": True, "fps": round(guardian.fps, 1)}

    # ------------------------------------------------------------------ auth
    @app.post("/api/login")
    async def login(request: Request):
        ip = client_ip(request)
        wait = limiter.locked_for(ip)
        if wait > 0:
            raise HTTPException(429, f"Too many failed attempts. Try again in {int(wait // 60) + 1} min.")
        data = await json_body(request, 1024)
        password = str(data.get("password", ""))[:256]
        stored = secrets.get("password_hash", "")
        ok = await asyncio.to_thread(verify_password, password, stored) if stored else False
        if ok and totp is not None:
            ok = totp.verify(str(data.get("code", ""))[:12])
        if not ok:
            limiter.failure(ip)
            audit(ip, "login_failed")
            await asyncio.sleep(0.5)  # slow down guessing further
            # One generic message: never reveal which factor was wrong.
            raise HTTPException(401, "Wrong password or code" if totp else "Wrong password")
        limiter.success(ip)
        token, sess = sessions.create(ip)
        audit(ip, "login")
        resp = JSONResponse({"ok": True, "csrf": sess.csrf})
        resp.set_cookie(COOKIE, token, httponly=True, secure=tls, samesite="strict",
                        max_age=int(cfg.web.session_hours * 3600), path="/")
        return resp

    @app.post("/api/logout")
    async def logout(request: Request, sess=Depends(csrf_session)):
        sessions.revoke(request.cookies.get(COOKIE))
        audit(request, "logout")
        resp = JSONResponse({"ok": True})
        resp.delete_cookie(COOKIE, path="/")
        return resp

    @app.get("/api/session")
    async def session_info(sess=Depends(current_session)):
        return {"csrf": sess.csrf, "expires": sess.expires, "version": __version__}

    # ------------------------------------------------------------------ status & video
    @app.get("/api/status")
    async def status(sess=Depends(current_session)):
        return guardian.telemetry()

    @app.get("/api/snapshot.jpg")
    async def snapshot(sess=Depends(current_session)):
        jpeg, _ = await asyncio.to_thread(guardian.wait_jpeg, -1, 0.5)
        if not jpeg:
            raise HTTPException(503, "No frame yet")
        return Response(jpeg, media_type="image/jpeg")

    @app.get("/api/stream.mjpg")
    async def stream(request: Request, sess=Depends(current_session)):
        if state["streams"] >= MAX_STREAMS:
            raise HTTPException(429, "Too many viewers")
        state["streams"] += 1

        async def gen():
            last = -1
            try:
                while not await request.is_disconnected():
                    jpeg, last_new = await asyncio.to_thread(guardian.wait_jpeg, last, 1.0)
                    if jpeg is None or last_new == last:
                        continue
                    last = last_new
                    yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                           + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
            finally:
                state["streams"] -= 1

        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame",
                                 headers={"Cache-Control": "no-store"})

    # ------------------------------------------------------------------ events
    @app.get("/api/events")
    async def events(limit: int = 50, before: int | None = None, kind: str | None = None,
                     sess=Depends(current_session)):
        return {"events": guardian.store.events(limit, before, kind),
                "stats": guardian.store.stats(time.time() - 86400)}

    @app.post("/api/events/{event_id}/ack")
    async def ack(event_id: int, request: Request, sess=Depends(csrf_session)):
        if not guardian.store.acknowledge(event_id):
            raise HTTPException(404, "No such event")
        audit(request, "ack_event", {"id": event_id})
        return {"ok": True}

    @app.get("/api/events/{event_id}/snapshot")
    async def event_snapshot(event_id: int, sess=Depends(current_session)):
        ev = guardian.store.event(event_id)
        data = guardian.store.read_file(ev["snapshot"]) if ev and ev.get("snapshot") else None
        if data is None:
            raise HTTPException(404, "No snapshot")
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})

    @app.get("/api/events/{event_id}/clip.mjpg")
    async def event_clip(event_id: int, request: Request, sess=Depends(current_session)):
        from ..evidence import unpack_clip
        ev = guardian.store.event(event_id)
        blob = guardian.store.read_file(ev["clip"]) if ev and ev.get("clip") else None
        if blob is None:
            raise HTTPException(404, "No clip (yet)")
        fps, frames = unpack_clip(blob)

        async def gen():
            delay = 1.0 / max(1.0, fps)
            for f in frames:
                if await request.is_disconnected():
                    return
                yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(f)).encode()
                       + b"\r\n\r\n" + f + b"\r\n")
                await asyncio.sleep(delay)

        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    # ------------------------------------------------------------------ v2: evidence & privacy
    @app.get("/api/evidence/verify")
    async def evidence_verify(sess=Depends(current_session)):
        report = await asyncio.to_thread(guardian.store.chain.verify)
        return report.to_dict()

    @app.post("/api/evidence/export")
    async def evidence_export(request: Request, sess=Depends(csrf_session)):
        import tempfile
        tmp = Path(tempfile.mkdtemp()) / f"guardian-evidence-{time.strftime('%Y%m%d-%H%M%S')}.zip"
        await asyncio.to_thread(guardian.store.chain.export, tmp, guardian.store)
        audit(request, "evidence_exported", {"file": tmp.name})
        return FileResponse(tmp, media_type="application/zip", filename=tmp.name)

    @app.get("/api/privacy")
    async def get_privacy(sess=Depends(current_session)):
        return guardian.privacy_state()

    @app.put("/api/privacy")
    async def put_privacy(request: Request, sess=Depends(csrf_session)):
        data = await json_body(request, 65536)
        try:
            res = guardian.set_privacy(data.get("blur_people"), data.get("masks"))
        except (ValueError, TypeError) as exc:
            raise HTTPException(400, str(exc))
        audit(request, "privacy_updated", {"blur_people": res["blur_people"], "masks": len(res["masks"])})
        return res

    @app.get("/api/audit")
    async def audit_log(limit: int = 100, sess=Depends(current_session)):
        return {"audit": guardian.store.audit_log(limit)}

    # ------------------------------------------------------------------ control
    @app.post("/api/mode")
    async def mode(request: Request, sess=Depends(csrf_session)):
        data = await json_body(request)
        armed = bool(data.get("armed"))
        guardian.set_armed(armed)
        audit(request, "arm" if armed else "disarm")
        return {"armed": guardian.armed}

    @app.get("/api/zones")
    async def get_zones(sess=Depends(current_session)):
        return {"zones": [z.to_dict() for z in guardian.engine.zones]}

    @app.put("/api/zones")
    async def put_zones(request: Request, sess=Depends(csrf_session)):
        data = await json_body(request, 65536)
        try:
            zones = guardian.set_zones(data.get("zones", []))
        except (ValueError, TypeError) as exc:
            raise HTTPException(400, str(exc))
        audit(request, "zones_updated", {"count": len(zones)})
        return {"zones": [z.to_dict() for z in zones]}

    @app.post("/api/patrol")
    async def patrol(request: Request, sess=Depends(csrf_session)):
        data = await json_body(request)
        if data.get("action") == "start":
            ok = guardian.drive.start_patrol()
            if not ok:
                raise HTTPException(409, "Cannot start patrol (already patrolling or e-stop engaged)")
            audit(request, "patrol_start")
        else:
            guardian.drive.stop_patrol()
            audit(request, "patrol_stop")
        return {"patrolling": guardian.drive.patrolling}

    @app.post("/api/estop")
    async def estop(request: Request, sess=Depends(csrf_session)):
        data = await json_body(request)
        if data.get("engage", True):
            guardian.drive.emergency_stop()
            audit(request, "estop_engaged")
        else:
            guardian.drive.release_estop()
            audit(request, "estop_released")
        return {"estop": guardian.drive.status().estop}

    # ------------------------------------------------------------------ v3 autonomy
    def _nav():
        if guardian.nav is None:
            raise HTTPException(409, "Navigation is not available on this robot")
        return guardian.nav

    @app.get("/api/nav")
    async def nav_status(sess=Depends(current_session)):
        nav = _nav()
        return {**nav.status(), "places": sorted(nav.places)}

    @app.post("/api/mission")
    async def mission(request: Request, sess=Depends(csrf_session)):
        nav = _nav()
        data = await json_body(request)
        kind = str(data.get("kind", ""))
        place = str(data.get("place", ""))
        if kind in ("goto", "investigate") and place not in nav.places:
            raise HTTPException(400, "Unknown place")
        if guardian.drive.status().estop and kind != "cancel":
            raise HTTPException(409, "Release the emergency stop first")
        if kind == "goto":
            nav.goto(place)
        elif kind == "investigate":
            nav.investigate(place, "operator request")
        elif kind == "patrol":
            places = [p for p in data.get("places") or guardian.cfg.autonomy.patrol_places if p in nav.places]
            if not places:
                raise HTTPException(400, "No valid patrol places")
            nav.patrol(places)
        elif kind == "dock":
            nav.dock()
        elif kind == "cancel":
            nav.cancel("operator")
        else:
            raise HTTPException(400, "kind must be goto, investigate, patrol, dock or cancel")
        audit(request, "mission", {"kind": kind, "place": place})
        return nav.status()

    @app.get("/api/map.png")
    async def map_png(sess=Depends(current_session)):
        nav = _nav()
        png = await asyncio.to_thread(nav.grid.to_png)
        return Response(png, media_type="image/png", headers={"Cache-Control": "no-store"})

    @app.get("/api/map.json")
    async def map_meta(sess=Depends(current_session)):
        g = _nav().grid
        return {"width": g.w, "height": g.h, "resolution": g.res, "origin": [0.0, 0.0]}

    # ------------------------------------------------------------------ v4 camera link & attestation
    @app.post("/api/camera-alert")
    async def camera_alert(request: Request):
        if guardian.link is None:
            raise HTTPException(404, "No linked cameras configured")
        body = await request.body()
        if len(body) > 4096:
            raise HTTPException(413, "Too large")
        try:
            alert = guardian.link.verify(body, request.headers.get("x-gd-timestamp"),
                                         request.headers.get("x-gd-signature"))
        except ValueError as exc:
            log.warning("Rejected camera alert from %s: %s", request.client.host if request.client else "?", exc)
            raise HTTPException(401, "Rejected")
        inv = guardian.camera_alert(alert)
        return {"accepted": True, "investigation": inv.to_dict()}

    fw_cache: dict = {}

    @app.get("/api/attest")
    async def attest(nonce: str):
        if guardian.identity is None:
            raise HTTPException(404, "No hardware identity configured")
        try:
            raw = bytes.fromhex(nonce)
        except ValueError:
            raise HTTPException(400, "nonce must be hex")
        if not 16 <= len(raw) <= 64:
            raise HTTPException(400, "nonce must be 16-64 bytes")
        if "fw" not in fw_cache:
            from ..security.puf import firmware_hash
            fw_cache["fw"] = await asyncio.to_thread(firmware_hash, Path(__file__).resolve().parents[1])
        fw = fw_cache["fw"]
        return {**guardian.identity.attest(raw, fw), "public_key": guardian.identity.public_key().hex()}

    @app.post("/api/sim")
    async def sim(request: Request, sess=Depends(csrf_session)):
        data = await json_body(request)
        if not guardian.sim_action(str(data.get("action", ""))):
            raise HTTPException(400, "Simulator action not available")
        return {"ok": True}

    # ------------------------------------------------------------------ websocket
    def origin_ok(ws: WebSocket) -> bool:
        origin = ws.headers.get("origin")
        host = ws.headers.get("host")
        if not origin or not host:
            return False
        return urlparse(origin).netloc == host

    @app.websocket("/ws")
    async def websocket(ws: WebSocket):
        token = ws.cookies.get(COOKIE)
        sess = sessions.get(token)
        if sess is None or not origin_ok(ws):
            await ws.close(code=4401)
            return
        await ws.accept()
        ip = ws.client.host if ws.client else "unknown"
        client_id = id(ws)
        loop = asyncio.get_running_loop()
        queue = guardian.bus.subscribe(loop)
        await ws.send_json({"type": "telemetry", **guardian.telemetry()})

        async def sender():
            while True:
                msg = await queue.get()
                await ws.send_json(msg)

        send_task = asyncio.create_task(sender())
        bucket, bucket_ts = 60.0, time.monotonic()  # token bucket: 60 msgs/s burst, 40/s sustained
        try:
            while True:
                raw = await ws.receive_text()
                now = time.monotonic()
                bucket = min(60.0, bucket + (now - bucket_ts) * 40)
                bucket_ts = now
                if bucket < 1:
                    continue
                bucket -= 1
                if len(raw) > 512 or sessions.get(token) is None:
                    break  # oversized message or session revoked/expired
                try:
                    msg = json.loads(raw)
                except ValueError:
                    continue
                kind = msg.get("type") if isinstance(msg, dict) else None
                if kind == "drive":
                    holder, ts = state["driver"], state["driver_ts"]
                    if holder not in (None, client_id) and time.monotonic() - ts < DRIVER_LOCK_SECONDS:
                        await ws.send_json({"type": "driver_busy"})
                        continue
                    if holder != client_id:
                        audit(ip, "took_control")
                    state["driver"], state["driver_ts"] = client_id, time.monotonic()
                    try:
                        left, right = float(msg.get("left", 0)), float(msg.get("right", 0))
                    except (TypeError, ValueError):
                        continue
                    guardian.drive.command(left, right)
                elif kind == "stop":
                    guardian.drive.stop()
                elif kind == "ping":
                    await ws.send_json({"type": "pong", "t": msg.get("t")})
        except WebSocketDisconnect:
            pass
        finally:
            send_task.cancel()
            guardian.bus.unsubscribe(queue)
            if state["driver"] == client_id:
                state["driver"] = None
                guardian.drive.stop()  # never leave the robot moving when its driver leaves
            try:
                await ws.close()
            except Exception:
                pass

    return app
