"""v4: fixed cameras call the robot to investigate.

A fixed camera (another Guardian Drive in "fixed" mode, Frigate, Home Assistant, a doorbell, a
PIR sensor on an ESP32 ...) POSTs a small JSON alert to /api/camera-alert. The robot maps the
camera to a place on its map, drives there and looks with its own AI, then reports whether it
*confirmed* the threat (a person seen) or found nothing. One cheap fixed camera + one roaming robot
covers blind spots and filters false alarms (a moving shadow is not "confirmed").

Authentication is an HMAC-SHA256 over "<timestamp>.<raw body>" with a per-camera secret, sent as
    X-GD-Timestamp: <unix seconds>
    X-GD-Signature: sha256=<hex>
Requests older than 60 s, or with a signature already seen (replay), are rejected. No session
cookie is needed, so these endpoints sit outside the operator login (they never return video).
"""
from __future__ import annotations

import hashlib
import hmac
import json
import threading
import time
from collections import OrderedDict

MAX_SKEW_S = 60


def sign(secret: str, body: bytes, ts: int | None = None) -> dict[str, str]:
    ts = int(time.time()) if ts is None else ts
    mac = hmac.new(secret.encode(), f"{ts}.".encode() + body, hashlib.sha256).hexdigest()
    return {"X-GD-Timestamp": str(ts), "X-GD-Signature": f"sha256={mac}", "Content-Type": "application/json"}


class CameraLink:
    def __init__(self, cameras: dict[str, dict], now=time.time) -> None:
        """cameras: name -> {"secret": str, "place": str}"""
        self.cameras = cameras
        self.now = now
        self._seen: OrderedDict[str, float] = OrderedDict()
        self._lock = threading.Lock()
        self.rejected = 0

    def verify(self, body: bytes, ts_header: str | None, sig_header: str | None) -> dict:
        """Returns the parsed alert ({camera, kind, detail, place}) or raises ValueError."""
        try:
            ts = int(ts_header or "")
        except ValueError:
            raise self._reject("missing timestamp")
        if abs(self.now() - ts) > MAX_SKEW_S:
            raise self._reject("stale or future timestamp")
        try:
            data = json.loads(body)
        except ValueError:
            raise self._reject("bad JSON")
        cam = self.cameras.get(str(data.get("camera", "")))
        if cam is None:
            raise self._reject("unknown camera")
        expected = "sha256=" + hmac.new(cam["secret"].encode(), f"{ts}.".encode() + body,
                                        hashlib.sha256).hexdigest()
        if not sig_header or not hmac.compare_digest(expected, sig_header):
            raise self._reject("bad signature")
        with self._lock:
            if sig_header in self._seen:
                raise self._reject("replayed request")
            self._seen[sig_header] = ts
            while len(self._seen) > 1000 or (self._seen and next(iter(self._seen.values())) < self.now() - 120):
                self._seen.popitem(last=False)
        return {"camera": data["camera"], "kind": str(data.get("kind", "motion"))[:40],
                "detail": str(data.get("detail", ""))[:200], "place": cam["place"]}

    def _reject(self, why: str) -> ValueError:
        self.rejected += 1
        return ValueError(why)


class Investigation:
    """Tracks one dispatched investigation until the robot has looked at the place."""

    def __init__(self, alert: dict, event_id: int | None = None) -> None:
        self.alert = alert
        self.event_id = event_id
        self.started = time.time()
        self.arrived_at: float | None = None
        self.people_seen = 0
        self.outcome: str | None = None   # confirmed | nothing_found | failed

    def to_dict(self) -> dict:
        return {"camera": self.alert["camera"], "place": self.alert["place"], "kind": self.alert["kind"],
                "started": self.started, "arrived_at": self.arrived_at, "outcome": self.outcome,
                "people_seen": self.people_seen}
