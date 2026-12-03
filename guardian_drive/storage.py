"""Event and audit storage (SQLite) plus snapshot files.

SQLite is ideal on a Pi: zero setup, a single file, crash-safe in WAL mode.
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


class EventStore:
    def __init__(self, data_dir: Path, retention_days: int = 30) -> None:
        self.dir = Path(data_dir)
        self.snap_dir = self.dir / "snapshots"
        self.snap_dir.mkdir(parents=True, exist_ok=True)
        self.retention_days = retention_days
        self._lock = threading.Lock()
        self.db = sqlite3.connect(self.dir / "guardian.db", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)
        self.db.commit()

    # -- events -----------------------------------------------------------
    def save_snapshot(self, frame: np.ndarray, ts: float) -> str:
        name = time.strftime("%Y%m%d-%H%M%S", time.localtime(ts)) + f"-{int(ts * 1000) % 1000:03d}.jpg"
        cv2.imwrite(str(self.snap_dir / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return name

    def add_event(self, threat, snapshot: str | None = None) -> int:
        with self._lock:
            cur = self.db.execute(
                "INSERT INTO events (ts, kind, score, severity, message, label, track_id, zone, snapshot)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                (threat.ts, threat.kind, threat.score, threat.severity, threat.message,
                 threat.label, threat.track_id, threat.zone, snapshot))
            self.db.commit()
            return int(cur.lastrowid)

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
        # Only serve plain file names that exist inside the snapshot dir (no path traversal).
        if not name or "/" in name or "\\" in name or name.startswith("."):
            return None
        p = (self.snap_dir / name).resolve()
        if p.parent != self.snap_dir.resolve() or not p.is_file():
            return None
        return p

    # -- audit log -------------------------------------------------------
    def audit(self, actor: str, action: str, detail: dict | str | None = None) -> None:
        if isinstance(detail, dict):
            detail = json.dumps(detail, separators=(",", ":"))
        with self._lock:
            self.db.execute("INSERT INTO audit (ts, actor, action, detail) VALUES (?,?,?,?)",
                            (time.time(), actor[:64], action[:64], (detail or "")[:500]))
            self.db.commit()

    def audit_log(self, limit: int = 100) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self.db.execute(
                "SELECT * FROM audit ORDER BY id DESC LIMIT ?", (max(1, min(1000, limit)),)).fetchall()]

    # -- housekeeping ----------------------------------------------------
    def prune(self) -> int:
        cutoff = time.time() - self.retention_days * 86400
        with self._lock:
            old = self.db.execute("SELECT snapshot FROM events WHERE ts < ? AND snapshot IS NOT NULL",
                                  (cutoff,)).fetchall()
            self.db.execute("DELETE FROM events WHERE ts < ?", (cutoff,))
            self.db.execute("DELETE FROM audit WHERE ts < ?", (cutoff,))
            self.db.commit()
        for r in old:
            try:
                (self.snap_dir / r["snapshot"]).unlink(missing_ok=True)
            except OSError:
                pass
        return len(old)

    def close(self) -> None:
        with self._lock:
            self.db.close()
