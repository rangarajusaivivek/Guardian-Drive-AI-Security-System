"""Authentication primitives.

  * Passwords: scrypt (memory-hard, stdlib) with a per-password random salt.
  * Sessions: 256-bit random tokens; only their SHA-256 is kept server-side,
    so a memory dump doesn't yield usable cookies.
  * CSRF: per-session token that must accompany every state-changing request
    (sent in the X-CSRF-Token header). Combined with SameSite=Strict cookies.
  * Brute force: per-IP failed-login counter with temporary lockout.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import threading
import time
from dataclasses import dataclass
from pathlib import Path

SCRYPT_N, SCRYPT_R, SCRYPT_P = 2 ** 14, 8, 1


def hash_password(password: str) -> str:
    if len(password) < 10:
        raise ValueError("Password must be at least 10 characters")
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(password.encode(), salt=salt, n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P, dklen=32)
    b64 = lambda b: base64.b64encode(b).decode()
    return f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${b64(salt)}${b64(dk)}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, n, r, p, salt_b64, dk_b64 = stored.split("$")
        if algo != "scrypt":
            return False
        salt, expected = base64.b64decode(salt_b64), base64.b64decode(dk_b64)
        dk = hashlib.scrypt(password.encode(), salt=salt, n=int(n), r=int(r), p=int(p), dklen=len(expected))
        return hmac.compare_digest(dk, expected)
    except (ValueError, TypeError):
        return False


# --------------------------------------------------------------------------- secrets file

def _toml_str(v: str) -> str:
    return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'


def load_secrets(path: Path) -> dict:
    import tomllib
    if not path.is_file():
        return {}
    with open(path, "rb") as fh:
        return tomllib.load(fh)


def save_secrets(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "# Guardian Drive secrets - keep private, never commit.\n" + "".join(
        f"{k} = {_toml_str(str(v))}\n" for k, v in sorted(data.items()) if v is not None)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(body, encoding="utf-8")
    try:
        tmp.chmod(0o600)
    except OSError:
        pass  # Windows
    tmp.replace(path)


# --------------------------------------------------------------------------- sessions

@dataclass
class Session:
    csrf: str
    ip: str
    created: float
    expires: float


class SessionStore:
    def __init__(self, ttl_hours: float = 12, max_sessions: int = 20) -> None:
        self.ttl = ttl_hours * 3600
        self.max_sessions = max_sessions
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _key(token: str) -> str:
        return hashlib.sha256(token.encode()).hexdigest()

    def create(self, ip: str) -> tuple[str, Session]:
        token = secrets.token_urlsafe(32)
        now = time.time()
        sess = Session(csrf=secrets.token_urlsafe(24), ip=ip, created=now, expires=now + self.ttl)
        with self._lock:
            self._purge(now)
            if len(self._sessions) >= self.max_sessions:  # evict oldest
                oldest = min(self._sessions, key=lambda k: self._sessions[k].created)
                del self._sessions[oldest]
            self._sessions[self._key(token)] = sess
        return token, sess

    def get(self, token: str | None) -> Session | None:
        if not token or len(token) > 100:
            return None
        with self._lock:
            sess = self._sessions.get(self._key(token))
            if sess and sess.expires < time.time():
                del self._sessions[self._key(token)]
                return None
            return sess

    def revoke(self, token: str | None) -> None:
        if token:
            with self._lock:
                self._sessions.pop(self._key(token), None)

    def revoke_all(self) -> None:
        with self._lock:
            self._sessions.clear()

    def _purge(self, now: float) -> None:
        for k in [k for k, s in self._sessions.items() if s.expires < now]:
            del self._sessions[k]

    def __len__(self) -> int:
        return len(self._sessions)


class LoginLimiter:
    """Locks an IP out after `max_attempts` failures within the lockout window."""

    def __init__(self, max_attempts: int = 5, lockout_minutes: float = 15) -> None:
        self.max_attempts = max_attempts
        self.window = lockout_minutes * 60
        self._fails: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def _recent(self, ip: str, now: float) -> list[float]:
        fails = [t for t in self._fails.get(ip, []) if now - t < self.window]
        self._fails[ip] = fails
        return fails

    def locked_for(self, ip: str) -> float:
        """Seconds remaining in lockout (0 if not locked)."""
        now = time.time()
        with self._lock:
            fails = self._recent(ip, now)
            if len(fails) >= self.max_attempts:
                return max(0.0, self.window - (now - fails[-self.max_attempts]))
            return 0.0

    def failure(self, ip: str) -> None:
        with self._lock:
            self._recent(ip, time.time()).append(time.time())

    def success(self, ip: str) -> None:
        with self._lock:
            self._fails.pop(ip, None)
