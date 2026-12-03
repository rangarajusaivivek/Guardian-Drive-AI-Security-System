"""Backup alert channels (v3): when Wi-Fi or the internet is down - or being jammed.

* SmsChannel  - a cellular modem (SIM7600 / SIM800 style) on a serial port, standard GSM AT commands
                (AT+CMGF=1, AT+CMGS="<number>", text, Ctrl-Z).
* LoraChannel - a REYAX RYLR998/RYLR896 LoRa module (AT+SEND=<addr>,<len>,<data>) talking to a
                second module at home base (a Pi or ESP32 with a buzzer / phone bridge). Messages carry
                a truncated HMAC-SHA256 tag so the base station can reject forged alerts.
* Outbox      - every alert that couldn't go out over the internet is persisted (data/outbox.jsonl)
                and retried when connectivity returns, so nothing is silently lost.

Failover order for an alert: internet (ntfy/webhook) -> SMS (critical/high) -> LoRa (everything).
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import socket
import threading
import time
from pathlib import Path

log = logging.getLogger(__name__)


def internet_ok(host: str = "ntfy.sh", port: int = 443, timeout: float = 2.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def compact(threat) -> str:
    """One short line, ASCII only - fits an SMS segment and a LoRa packet."""
    text = f"GD {threat.severity.upper()} {threat.score} {threat.kind}: {threat.message}"
    return text.encode("ascii", "replace").decode()[:150]


class AtSerial:
    """Minimal AT-command transport over pyserial (or any object with write/read_until/reset_input_buffer)."""

    def __init__(self, port, baud: int = 115200, timeout: float = 5.0) -> None:
        if isinstance(port, str):
            import serial  # type: ignore  (pip install pyserial)
            port = serial.Serial(port, baud, timeout=timeout)
        self.port = port
        self.lock = threading.Lock()

    def command(self, cmd: str, expect: bytes = b"OK", timeout: float = 5.0) -> bytes:
        self.port.reset_input_buffer()
        self.port.write(cmd.encode() + b"\r\n")
        return self._wait(expect, timeout)

    def _wait(self, expect: bytes, timeout: float) -> bytes:
        buf = b""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            chunk = self.port.read_until(b"\n")
            if chunk:
                buf += chunk
                if expect in buf or b"ERROR" in buf:
                    break
        if expect not in buf:
            raise IOError(f"modem did not answer {expect!r}: {buf[-80:]!r}")
        return buf


class SmsChannel:
    name = "sms"

    def __init__(self, transport: AtSerial, numbers: list[str]) -> None:
        self.t, self.numbers = transport, numbers

    def send(self, text: str) -> bool:
        with self.t.lock:
            self.t.command("AT")
            self.t.command("AT+CMGF=1")  # text mode
            for n in self.numbers:
                self.t.port.reset_input_buffer()
                self.t.port.write(f'AT+CMGS="{n}"\r'.encode())
                self.t._wait(b">", 5)
                self.t.port.write(text.encode()[:160] + b"\x1a")  # Ctrl-Z sends
                self.t._wait(b"+CMGS", 30)
        return True


class LoraChannel:
    name = "lora"

    def __init__(self, transport: AtSerial, address: int, secret: str) -> None:
        self.t, self.address, self.secret = transport, address, secret.encode()

    def tag(self, text: str) -> str:
        return hmac.new(self.secret, text.encode(), hashlib.sha256).hexdigest()[:8]

    def send(self, text: str) -> bool:
        body = text[:200].replace(",", ";").replace("|", "/")  # ',' separates AT+SEND arguments
        payload = f"{body}|{self.tag(body)}"
        with self.t.lock:
            self.t.command(f"AT+SEND={self.address},{len(payload)},{payload}", expect=b"+OK", timeout=8)
        return True


def verify_lora(packet: str, secret: str) -> str | None:
    """Base-station side: returns the alert text if the tag is valid."""
    text, _, tag = packet.rpartition("|")
    good = hmac.new(secret.encode(), text.encode(), hashlib.sha256).hexdigest()[:8]
    return text if hmac.compare_digest(good, tag) else None


class Outbox:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def add(self, item: dict) -> None:
        with self._lock, open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(item) + "\n")

    def items(self) -> list[dict]:
        if not self.path.is_file():
            return []
        with self._lock:
            return [json.loads(l) for l in self.path.read_text(encoding="utf-8").splitlines() if l.strip()]

    def replace(self, items: list[dict]) -> None:
        with self._lock:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text("".join(json.dumps(i) + "\n" for i in items), encoding="utf-8")
            tmp.replace(self.path)


class BackupAlerts:
    """Decides the channel per alert and keeps an outbox for the internet path."""

    def __init__(self, outbox: Outbox, sms: SmsChannel | None = None, lora: LoraChannel | None = None,
                 online=internet_ok) -> None:
        self.outbox, self.sms, self.lora, self.online = outbox, sms, lora, online
        self.sent: dict[str, int] = {"sms": 0, "lora": 0}
        self.failed = 0

    def handle_offline(self, threat, event_id: int) -> list[str]:
        """Internet is down: queue for later and push through the backup channels now."""
        text = compact(threat)
        self.outbox.add({"event_id": event_id, "text": text, "severity": threat.severity, "ts": time.time()})
        used = []
        for ch, wanted in ((self.sms, threat.severity in ("critical", "high")), (self.lora, True)):
            if ch is None or not wanted:
                continue
            try:
                if ch.send(text):
                    self.sent[ch.name] += 1
                    used.append(ch.name)
            except Exception as exc:
                self.failed += 1
                log.warning("%s backup alert failed: %s", ch.name, exc)
        return used

    def flush(self, send_online) -> int:
        """Connectivity is back: deliver queued alerts through the normal channel."""
        items = self.outbox.items()
        if not items:
            return 0
        left, done = [], 0
        for it in items:
            try:
                send_online(it)
                done += 1
            except Exception:
                left.append(it)
        self.outbox.replace(left)
        return done
