"""Evidence integrity (v2): encrypted at rest, hash-chained and signed.

Vault
    AES-256-GCM for every snapshot and clip written to disk. The 32-byte key
    comes from $GUARDIAN_STORAGE_KEY (base64) if set - e.g. a systemd
    credential or a key on a USB stick that is removed when the robot is
    stored - otherwise from data/keys/storage.key (mode 0600).
    Honest limit: with the key file on the same SD card, encryption protects
    copies and backups of data/, not a thief who takes the whole card.

EvidenceChain
    An append-only log in SQLite. Every alert, clip and security-relevant
    action becomes an entry whose hash covers the previous entry's hash, the
    entry's canonical JSON and the SHA-256 of any file it refers to. Each hash
    is signed with the robot's Ed25519 key. Editing, deleting or reordering any
    entry - or swapping a snapshot - breaks verification from that point on.

    guardian-drive evidence verify          check the whole chain + files
    guardian-drive evidence export -o x.zip bundle for police / insurance,
                                            with a standalone verifier
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import secrets
import sqlite3
import threading
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

MAGIC = b"GDE1"
GENESIS = "0" * 64

SCHEMA = """
CREATE TABLE IF NOT EXISTS evidence (
    seq        INTEGER PRIMARY KEY AUTOINCREMENT,
    ts         REAL NOT NULL,
    kind       TEXT NOT NULL,
    ref_id     INTEGER,
    payload    TEXT NOT NULL,
    files      TEXT NOT NULL,
    prev_hash  TEXT NOT NULL,
    hash       TEXT NOT NULL,
    signature  TEXT NOT NULL
);
"""


def _chmod600(p: Path) -> None:
    try:
        p.chmod(0o600)
    except OSError:
        pass


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def entry_hash(prev_hash: str, seq: int, ts: float, kind: str, ref_id, payload: dict, files: dict) -> str:
    body = canonical({"seq": seq, "ts": round(ts, 6), "kind": kind, "ref": ref_id,
                      "payload": payload, "files": files})
    return sha256(prev_hash.encode() + body)


# ============================================================================ vault
class Vault:
    def __init__(self, key_dir: Path, enabled: bool = True) -> None:
        self.enabled = enabled
        self.key: bytes | None = None
        if not enabled:
            return
        env = os.environ.get("GUARDIAN_STORAGE_KEY")
        if env:
            self.key = base64.b64decode(env)
            self.source = "environment"
        else:
            key_dir.mkdir(parents=True, exist_ok=True)
            kp = key_dir / "storage.key"
            if not kp.is_file():
                kp.write_bytes(base64.b64encode(secrets.token_bytes(32)))
                _chmod600(kp)
            self.key = base64.b64decode(kp.read_bytes().strip())
            self.source = str(kp)
        if len(self.key) != 32:
            raise ValueError("Storage key must be 32 bytes (base64-encoded)")

    def encrypt(self, data: bytes, aad: bytes = b"") -> bytes:
        if not self.enabled:
            return data
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        nonce = secrets.token_bytes(12)
        return MAGIC + nonce + AESGCM(self.key).encrypt(nonce, data, aad or None)

    def decrypt(self, blob: bytes, aad: bytes = b"") -> bytes:
        if not blob.startswith(MAGIC):
            return blob  # plaintext (written with encryption off, or by v1)
        if self.key is None:
            raise ValueError("Encrypted file but no storage key configured")
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        nonce, ct = blob[4:16], blob[16:]
        return AESGCM(self.key).decrypt(nonce, ct, aad or None)

    def write(self, path: Path, data: bytes) -> Path:
        """Write (encrypted if enabled). Returns the actual path (".enc" appended when encrypted)."""
        out = path.with_name(path.name + ".enc") if self.enabled else path
        tmp = out.with_suffix(out.suffix + ".tmp")
        tmp.write_bytes(self.encrypt(data, aad=out.name.encode()))
        _chmod600(tmp)
        tmp.replace(out)
        return out

    def read(self, path: Path) -> bytes:
        return self.decrypt(path.read_bytes(), aad=path.name.encode() if path.name.endswith(".enc") else b"")


# ============================================================================ chain
@dataclass
class VerifyReport:
    ok: bool
    entries: int
    first_bad_seq: int | None
    problem: str
    files_checked: int
    public_key_fingerprint: str

    def to_dict(self) -> dict:
        return self.__dict__.copy()


class EvidenceChain:
    def __init__(self, db: sqlite3.Connection, lock: threading.Lock, key_dir: Path,
                 file_resolver=None) -> None:
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

        self.db, self._lock = db, lock
        with self._lock:
            self.db.executescript(SCHEMA)
            self.db.commit()
        key_dir.mkdir(parents=True, exist_ok=True)
        kp = key_dir / "evidence_ed25519.pem"
        if kp.is_file():
            self._sk = serialization.load_pem_private_key(kp.read_bytes(), password=None)
        else:
            self._sk = Ed25519PrivateKey.generate()
            kp.write_bytes(self._sk.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                                  serialization.NoEncryption()))
            _chmod600(kp)
        self.public_pem = self._sk.public_key().public_bytes(
            serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
        (key_dir / "evidence_ed25519.pub.pem").write_bytes(self.public_pem)
        self.fingerprint = sha256(self._sk.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw))[:32]
        self.file_resolver = file_resolver  # name -> bytes (decrypted) or None

    def append(self, kind: str, payload: dict, files: dict[str, str] | None = None,
               ref_id: int | None = None, ts: float | None = None) -> int:
        """Append an entry. `files` maps stored file name -> SHA-256 of its plaintext."""
        ts = time.time() if ts is None else ts
        files = files or {}
        with self._lock:
            row = self.db.execute("SELECT seq, hash FROM evidence ORDER BY seq DESC LIMIT 1").fetchone()
            prev_seq, prev_hash = (row[0], row[1]) if row else (0, GENESIS)
            seq = prev_seq + 1
            h = entry_hash(prev_hash, seq, ts, kind, ref_id, payload, files)
            sig = base64.b64encode(self._sk.sign(bytes.fromhex(h))).decode()
            self.db.execute(
                "INSERT INTO evidence (seq, ts, kind, ref_id, payload, files, prev_hash, hash, signature)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                (seq, ts, kind, ref_id, json.dumps(payload, sort_keys=True), json.dumps(files, sort_keys=True),
                 prev_hash, h, sig))
            self.db.commit()
        return seq

    def entries(self, since_seq: int = 0) -> list[dict]:
        with self._lock:
            rows = self.db.execute("SELECT seq, ts, kind, ref_id, payload, files, prev_hash, hash, signature"
                                   " FROM evidence WHERE seq > ? ORDER BY seq", (since_seq,)).fetchall()
        out = []
        for r in rows:
            out.append({"seq": r[0], "ts": r[1], "kind": r[2], "ref_id": r[3], "payload": json.loads(r[4]),
                        "files": json.loads(r[5]), "prev_hash": r[6], "hash": r[7], "signature": r[8]})
        return out

    def head(self) -> dict | None:
        e = self.entries_tail(1)
        return e[0] if e else None

    def entries_tail(self, n: int) -> list[dict]:
        with self._lock:
            row = self.db.execute("SELECT MAX(seq) FROM evidence").fetchone()
        top = row[0] or 0
        return self.entries(max(0, top - n))

    def verify(self, check_files: bool = True) -> VerifyReport:
        return verify_entries(self.entries(), self.public_pem,
                              self.file_resolver if check_files else None, self.fingerprint)

    def export(self, out: Path, store) -> Path:
        """Zip: chain (JSONL), public key, decrypted snapshots/clips, standalone verifier."""
        entries = self.entries()
        out.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("evidence.jsonl", "".join(json.dumps(e, sort_keys=True) + "\n" for e in entries))
            z.writestr("public_key.pem", self.public_pem)
            for e in entries:
                for name in e["files"]:
                    data = store.read_file(name)
                    if data is not None:
                        z.writestr(f"files/{name}", data)
            z.writestr("verify_evidence.py", STANDALONE_VERIFIER)
            z.writestr("README.txt", (
                "Guardian Drive evidence bundle\n"
                f"Exported: {time.strftime('%Y-%m-%d %H:%M:%S %Z')}\n"
                f"Entries: {len(entries)}\nSigning key fingerprint: {self.fingerprint}\n\n"
                "Verify with:  python verify_evidence.py  (needs: pip install cryptography)\n"
                "Each entry's hash covers the previous hash, the entry and the SHA-256 of its files;\n"
                "each hash is signed with the robot's Ed25519 key (public_key.pem).\n"
                "Clips (*.gdclip) can be converted to MP4 with:  guardian-drive evidence clip2mp4 <file>\n"))
        return out


def verify_entries(entries: list[dict], public_pem: bytes, file_resolver=None,
                   fingerprint: str = "") -> VerifyReport:
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives import serialization

    pk = serialization.load_pem_public_key(public_pem)
    prev, files_checked = GENESIS, 0
    purged = {n for e in entries if e["kind"] == "retention" for n in e["payload"].get("removed", [])}
    for i, e in enumerate(entries, start=1):
        def bad(msg):
            return VerifyReport(False, len(entries), e["seq"], msg, files_checked, fingerprint)
        if e["seq"] != i:
            return bad(f"sequence gap: expected {i}, found {e['seq']} (entry deleted or reordered)")
        if e["prev_hash"] != prev:
            return bad("previous-hash link broken (entry removed or reordered)")
        h = entry_hash(prev, e["seq"], e["ts"], e["kind"], e["ref_id"], e["payload"], e["files"])
        if h != e["hash"]:
            return bad("content does not match its hash (entry was edited)")
        try:
            pk.verify(base64.b64decode(e["signature"]), bytes.fromhex(h))
        except (InvalidSignature, ValueError):
            return bad("signature invalid (hash re-computed by someone without the robot's key)")
        if file_resolver is not None:
            for name, digest in e["files"].items():
                data = file_resolver(name)
                if data is None:
                    if name in purged:
                        continue  # deleted by the recorded retention policy
                    return bad(f"file missing: {name}")
                if sha256(data) != digest:
                    return bad(f"file altered: {name}")
                files_checked += 1
        prev = h
    return VerifyReport(True, len(entries), None, "chain intact", files_checked, fingerprint)


STANDALONE_VERIFIER = r'''"""Standalone verifier for a Guardian Drive evidence bundle. Needs: pip install cryptography"""
import base64, hashlib, json, sys, zipfile, os
from cryptography.hazmat.primitives import serialization

def canonical(o): return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()

def main(path="."):
    read = (lambda n: open(os.path.join(path, n), "rb").read()) if os.path.isdir(path) else \
           (lambda n, z=zipfile.ZipFile(path): z.read(n))
    pk = serialization.load_pem_public_key(read("public_key.pem"))
    prev = "0" * 64
    entries = [json.loads(l) for l in read("evidence.jsonl").decode().splitlines() if l.strip()]
    purged = {n for e in entries if e["kind"] == "retention" for n in e["payload"].get("removed", [])}
    for i, e in enumerate(entries, 1):
        body = canonical({"seq": e["seq"], "ts": round(e["ts"], 6), "kind": e["kind"], "ref": e["ref_id"],
                          "payload": e["payload"], "files": e["files"]})
        h = hashlib.sha256(prev.encode() + body).hexdigest()
        assert e["seq"] == i, f"entry {i}: sequence gap"
        assert e["prev_hash"] == prev and h == e["hash"], f"entry {i}: hash chain broken"
        pk.verify(base64.b64decode(e["signature"]), bytes.fromhex(h))
        for name, digest in e["files"].items():
            if name in purged:
                continue
            assert hashlib.sha256(read("files/" + name)).hexdigest() == digest, f"file altered: {name}"
        prev = h
    print(f"OK - {len(entries)} entries, chain and signatures intact, all files match")

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__)))
'''


# ============================================================================ clips
CLIP_MAGIC = b"GDCLIP1\n"


def pack_clip(frames: list[bytes], fps: float) -> bytes:
    import struct
    out = bytearray(CLIP_MAGIC)
    out += struct.pack("<fI", float(fps), len(frames))
    for f in frames:
        out += struct.pack("<I", len(f)) + f
    return bytes(out)


def unpack_clip(blob: bytes) -> tuple[float, list[bytes]]:
    import struct
    if not blob.startswith(CLIP_MAGIC):
        raise ValueError("not a Guardian Drive clip")
    off = len(CLIP_MAGIC)
    fps, n = struct.unpack_from("<fI", blob, off)
    off += 8
    frames = []
    for _ in range(n):
        (ln,) = struct.unpack_from("<I", blob, off)
        off += 4
        frames.append(blob[off:off + ln])
        off += ln
    return fps, frames


def clip_to_mp4(blob: bytes, out: Path) -> Path:
    import cv2
    import numpy as np

    fps, frames = unpack_clip(blob)
    first = cv2.imdecode(np.frombuffer(frames[0], np.uint8), cv2.IMREAD_COLOR)
    h, w = first.shape[:2]
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), max(1.0, fps), (w, h))
    for f in frames:
        img = cv2.imdecode(np.frombuffer(f, np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            vw.write(img)
    vw.release()
    return out
