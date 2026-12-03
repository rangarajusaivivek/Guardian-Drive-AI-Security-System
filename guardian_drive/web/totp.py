"""TOTP two-factor authentication (RFC 6238), dependency-free.

Works with Google Authenticator, Microsoft Authenticator, Authy, 1Password,
Bitwarden, etc. Codes are 6 digits, 30-second steps, +/- 1 step of clock drift.
A code can be used only once (replay protection).
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import struct
import threading
import time
from urllib.parse import quote


def new_secret() -> str:
    return base64.b32encode(secrets.token_bytes(20)).decode().rstrip("=")


def _key(secret: str) -> bytes:
    s = secret.strip().replace(" ", "").upper()
    return base64.b32decode(s + "=" * (-len(s) % 8))


def code_at(secret: str, counter: int, digits: int = 6) -> str:
    mac = hmac.new(_key(secret), struct.pack(">Q", counter), hashlib.sha1).digest()
    off = mac[-1] & 0x0F
    val = (struct.unpack(">I", mac[off:off + 4])[0] & 0x7FFFFFFF) % (10 ** digits)
    return str(val).zfill(digits)


def now_code(secret: str, t: float | None = None, step: int = 30) -> str:
    return code_at(secret, int((time.time() if t is None else t) // step))


def provisioning_uri(secret: str, account: str = "admin", issuer: str = "Guardian Drive") -> str:
    return (f"otpauth://totp/{quote(issuer)}:{quote(account)}?secret={secret}"
            f"&issuer={quote(issuer)}&algorithm=SHA1&digits=6&period=30")


class TotpVerifier:
    def __init__(self, secret: str, step: int = 30, window: int = 1) -> None:
        self.secret, self.step, self.window = secret, step, window
        self._last_counter = -1
        self._lock = threading.Lock()

    def verify(self, code: str, t: float | None = None) -> bool:
        code = (code or "").strip().replace(" ", "")
        if len(code) != 6 or not code.isdigit():
            return False
        now = int((time.time() if t is None else t) // self.step)
        with self._lock:
            for c in range(now - self.window, now + self.window + 1):
                if c <= self._last_counter:
                    continue  # already used: replay
                if hmac.compare_digest(code_at(self.secret, c), code):
                    self._last_counter = c
                    return True
        return False
