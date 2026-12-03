"""Event and audit storage (SQLite) plus encrypted snapshots and clips.

v2: every snapshot and clip is AES-256-GCM encrypted at rest (evidence.Vault),
and every event, clip, audit action and retention purge is appended to a
hash-chained, Ed25519-signed evidence log (evidence.EvidenceChain).
"""
from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .evidence import EvidenceChain, Vault, sha256

log = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          REAL NOT NULL,
    kind        TEXT NOT NULL,
    score       INTEGER NOT NULL,
    severity    TEXT NOT NULL,
    message     TEXT NOT NULL,
    label       TEXT,
    track_id    INTEGER,
    zone        TEXT,
    snapshot    TEXT,
    acknowledged INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_events_ts ON events(ts);
CREATE TABLE IF NOT EXISTS audit (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    ts      REAL NOT NULL,
    actor   TEXT NOT NULL,
    action  TEXT NOT NULL,
    detail  TEXT
);
CREATE INDEX IF NOT EXISTS idx_audit_ts ON audit(ts);
"""


def _safe_name(name: str) -> bool:
    return bool(name) and "/" not in name and "\\" not in name and not name.startswith(".") and ".." not in name


class EventStore:
    def __init__(self, data_dir: Path, retention_days: int = 30, encrypt: bool = True) -> None:
        self.dir = Path(data_dir)
        self.snap_dir = self.dir / "snapshots"
        self.clip_dir = self.dir / "clips"
        for d in (self.snap_dir, self.clip_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.retention_days = retention_days
        self._lock = threading.Lock()
        self.db = sqlite3.connect(self.dir / "guardian.db", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)
        cols = {r[1] for r in self.db.execute("PRAGMA table_info(events)")}
        if "clip" not in cols:  # v1 -> v2 migration
            self.db.execute("ALTER TABLE events ADD COLUMN clip TEXT")
        self.db.commit()
        self.vault = Vault(self.dir / "keys", enabled=encrypt)
        self.chain = EvidenceChain(self.db, self._lock, self.dir / "keys", file_resolver=self.read_file)

    # -- files ------------------------------------------------------------
    def _path_for(self, name: str) -> Path | None:
        if not _safe_name(name):
            return None
        base = self.clip_dir if ".gdclip" in name else self.snap_dir
        p = (base / name).resolve()
        if p.parent != base.resolve() or not p.is_file():
            return None
        return p

    def read_file(self, name: str) -> bytes | None:
        """Decrypted contents of a stored snapshot or clip (None if missing or unsafe name)."""
        p = self._path_for(name)
        if p is None:
            return None
        try:
            return self.vault.read(p)
        except Exception:
            log.warning("Could not decrypt %s (wrong key or file altered)", name)
            return None

    def save_snapshot(self, frame: np.ndarray, ts: float) -> tuple[str, str]:
        """Encode + encrypt a snapshot. Returns (stored name, SHA-256 of the JPEG)."""
        name = time.strftime("%Y%m%d-%H%M%S", time.localtime(ts)) + f"-{int(ts * 1000) % 1000:03d}.jpg"
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        data = buf.tobytes()
        out = self.vault.write(self.snap_dir / name, data)
        return out.name, sha256(data)

    def save_clip(self, event_id: int, blob: bytes, ts: float) -> str:
        name = f"clip-{event_id}-{int(ts)}.gdclip"
        out = self.vault.write(self.clip_dir / name, blob)
        with self._lock:
            self.db.execute("UPDATE events SET clip = ? WHERE id = ?", (out.name, event_id))
            self.db.commit()
        self.chain.append("clip", {"event_id": event_id, "bytes": len(blob)}, {out.name: sha256(blob)},
                          ref_id=event_id, ts=ts)
        return out.name

    # -- events -----------------------------------------------------------
    def add_event(self, threat, snapshot: str | None = None, snapshot_sha: str | None = None) -> int:
        with self._lock:
            cur = self.db.execute(
                "INSERT INTO events (ts, kind, score, severity, message, label, track_id, zone, snapshot)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                (threat.ts, threat.kind, threat.score, threat.severity, threat.message,
                 threat.label, threat.track_id, threat.zone, snapshot))
            self.db.commit()
            event_id = int(cur.lastrowid)
        payload = {"event_id": event_id, "kind": threat.kind, "score": threat.score, "severity": threat.severity,
                   "message": threat.message, "label": threat.label, "track_id": threat.track_id,
                   "zone": threat.zone}
        files = {snapshot: snapshot_sha} if snapshot and snapshot_sha else {}
        self.chain.append("event", payload, files, ref_id=event_id, ts=threat.ts)
        return event_id

    def events(self, limit: int = 50, before_id: int | None = None, kind: str | None = None) -> list[dict]:
        q, args = "SELECT * FROM events WHERE 1=1", []
        if before_id:
            q += " AND id < ?"
            args.append(before_id)
        if kind:
            q += " AND kind = ?"
            args.append(kind)
        q += " ORDER BY id DESC LIMIT ?"
        args.append(max(1, min(500, limit)))
        with self._lock:
            return [dict(r) for r in self.db.execute(q, args).fetchall()]

    def event(self, event_id: int) -> dict | None:
        with self._lock:
            r = self.db.execute("SELECT * FROM events WHERE id = ?", (event_id,)).fetchone()
        return dict(r) if r else None

    def acknowledge(self, event_id: int) -> bool:
        with self._lock:
            cur = self.db.execute("UPDATE events SET acknowledged = 1 WHERE id = ?", (event_id,))
            self.db.commit()
            return cur.rowcount > 0

    def stats(self, since: float) -> dict:
        with self._lock:
            rows = self.db.execute(
                "SELECT kind, COUNT(*) AS n, MAX(score) AS top FROM events WHERE ts >= ? GROUP BY kind",
                (since,)).fetchall()
            unack = self.db.execute("SELECT COUNT(*) FROM events WHERE acknowledged = 0").fetchone()[0]
        return {"by_kind": {r["kind"]: {"count": r["n"], "max_score": r["top"]} for r in rows},
                "unacknowledged": unack}

    def snapshot_path(self, name: str) -> Path | None:
        return self._path_for(name)

    # -- audit log (also chained, so it is tamper-evident) -----------------
    def audit(self, actor: str, action: str, detail: dict | str | None = None) -> None:
        if isinstance(detail, dict):
            detail = json.dumps(detail, separators=(",", ":"))
        ts = time.time()
        with self._lock:
            self.db.execute("INSERT INTO audit (ts, actor, action, detail) VALUES (?,?,?,?)",
                            (ts, actor[:64], action[:64], (detail or "")[:500]))
            self.db.commit()
        self.chain.append("audit", {"actor": actor[:64], "action": action[:64], "detail": (detail or "")[:500]},
                          ts=ts)

    def audit_log(self, limit: int = 100) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self.db.execute(
                "SELECT * FROM audit ORDER BY id DESC LIMIT ?", (max(1, min(1000, limit)),)).fetchall()]

    # -- housekeeping -----------------------------------------------------
    def prune(self) -> int:
        """Delete old events and files; the purge itself is recorded in the evidence chain."""
        cutoff = time.time() - self.retention_days * 86400
        with self._lock:
            old = self.db.execute("SELECT snapshot, clip FROM events WHERE ts < ?", (cutoff,)).fetchall()
            self.db.execute("DELETE FROM events WHERE ts < ?", (cutoff,))
            self.db.execute("DELETE FROM audit WHERE ts < ?", (cutoff,))
            self.db.commit()
        removed = []
        for r in old:
            for name in (r["snapshot"], r["clip"]):
                p = self._path_for(name) if name else None
                if p is not None:
                    try:
                        p.unlink()
                        removed.append(name)
                    except OSError:
                        pass
        if removed:
            self.chain.append("retention", {"removed": sorted(removed), "older_than_days": self.retention_days})
        return len(removed)

    def close(self) -> None:
        with self._lock:
            self.db.close()
