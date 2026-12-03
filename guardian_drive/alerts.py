"""Push notifications for alerts.

Supported channels (all optional, configured in [alerts]):
  * ntfy  - free phone push notifications (https://ntfy.sh, or self-hosted)
            with the snapshot attached.
  * webhook - JSON POST to any URL (Discord, Slack, Home Assistant, n8n ...)

Sending happens on a background thread with a bounded queue so a slow or dead
network never stalls the vision pipeline.
"""
from __future__ import annotations

import logging
import queue
import threading

log = logging.getLogger(__name__)

NTFY_PRIORITY = {"critical": "urgent", "high": "high", "medium": "default", "low": "low"}


class Notifier:
    def __init__(self, cfg, secrets: dict | None = None) -> None:
        self.cfg = cfg
        self.secrets = secrets or {}
        self.enabled = bool(cfg.ntfy_url or cfg.webhook_url)
        self._q: queue.Queue = queue.Queue(maxsize=50)
        self.sent = 0
        self.failed = 0
        if self.enabled:
            threading.Thread(target=self._worker, name="notifier", daemon=True).start()
            log.info("Alerts enabled: %s", ", ".join(
                n for n, v in (("ntfy", cfg.ntfy_url), ("webhook", cfg.webhook_url)) if v))

    def notify(self, threat, event_id: int, snapshot: tuple[str, bytes] | None = None) -> None:
        """snapshot: (file name, decrypted JPEG bytes) or None."""
        if not self.enabled:
            return
        try:
            self._q.put_nowait((threat, event_id, snapshot))
        except queue.Full:
            self.failed += 1
            log.warning("Alert queue full - dropping alert %s", event_id)

    def _worker(self) -> None:
        import httpx

        with httpx.Client(timeout=10) as client:
            while True:
                threat, event_id, snapshot = self._q.get()
                for name, fn in (("ntfy", self._ntfy), ("webhook", self._webhook)):
                    try:
                        fn(client, threat, event_id, snapshot)
                    except Exception as exc:
                        self.failed += 1
                        log.warning("%s alert failed: %s", name, exc)

    def _ntfy(self, client, threat, event_id, snapshot) -> None:
        if not self.cfg.ntfy_url:
            return
        headers = {
            "Title": f"Guardian Drive: {threat.kind.replace('_', ' ')} ({threat.severity})",
            "Priority": NTFY_PRIORITY.get(threat.severity, "default"),
            "Tags": "rotating_light" if threat.score >= 80 else "warning",
        }
        token = self.secrets.get("ntfy_token")
        if token:
            headers["Authorization"] = f"Bearer {token}"
        if snapshot and self.cfg.attach_snapshot:
            name, data = snapshot
            headers["Message"] = threat.message
            headers["Filename"] = name.replace(".enc", "")
            r = client.put(self.cfg.ntfy_url, content=data, headers=headers)
        else:
            r = client.post(self.cfg.ntfy_url, content=threat.message.encode(), headers=headers)
        r.raise_for_status()
        self.sent += 1

    def _webhook(self, client, threat, event_id, snapshot) -> None:
        if not self.cfg.webhook_url:
            return
        payload = {"source": "guardian-drive", "event_id": event_id, **threat.to_dict(),
                   # "content" makes Discord webhooks render a message out of the box
                   "content": f"[{threat.severity.upper()}] {threat.message}"}
        headers = {}
        secret = self.secrets.get("webhook_secret")
        if secret:
            import hashlib
            import hmac
            import json as _json
            body = _json.dumps(payload, separators=(",", ":")).encode()
            headers["X-Guardian-Signature"] = "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
            headers["Content-Type"] = "application/json"
            r = client.post(self.cfg.webhook_url, content=body, headers=headers)
        else:
            r = client.post(self.cfg.webhook_url, json=payload)
        r.raise_for_status()
        self.sent += 1
