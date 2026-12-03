"""v4: hardware-rooted device identity from an SRAM PUF.

A Physically Unclonable Function turns manufacturing variation into a device fingerprint: each SRAM
cell powers up to 0 or 1 depending on tiny transistor mismatches, so the start-up pattern is unique
per chip but noisy between reads. This module

1. **emulates** an SRAM PUF (per-cell mismatch, thermal noise growing with temperature, ageing),
   because a Raspberry Pi does not expose its SRAM power-up state to Linux. On real hardware the
   same code takes the bits from an external SRAM chip or a microcontroller (e.g. an RP2040 that
   dumps uninitialised RAM before its firmware clears it) - see `SramDumpPuf`.
2. turns the noisy bits into a stable 256-bit key with a **fuzzy extractor**: dark-bit masking
   (enrol from many reads, keep only cells that never flipped) + the code-offset construction with
   a repetition code and majority decoding. Only the public *helper data* is stored; the key is
   re-derived at every boot and never written to disk.
3. derives an **Ed25519 identity** from the key and implements **challenge-response attestation**:
   a verifier sends a nonce, the robot signs nonce + firmware hash + timestamp.
4. can derive the **evidence-signing key** from the PUF, so a cloned SD card cannot sign evidence.

Metrics reported by `evaluate()` are the standard PUF figures: intra-distance (reliability),
inter-distance (uniqueness, ideal 50 %), bit-aliasing, and key-reconstruction failure rate.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

N_CELLS = 8192         # emulated SRAM bits read at power-up
KEY_BITS = 256
REP = 7                # repetition-code length (odd): corrects up to 3 flips per key bit
ENROL_READS = 25


# ============================================================================ the PUF
class EmulatedSramPuf:
    """SRAM start-up model: value = sign(mismatch + thermal noise).

    mismatch ~ N(0, 1) per cell (fixed per chip, from `chip_seed`); noise sigma grows with
    temperature; ageing slowly shifts the mismatch (NBTI-like drift).
    """

    def __init__(self, chip_seed: int, n_cells: int = N_CELLS, noise_sigma: float = 0.12) -> None:
        rng = np.random.default_rng(chip_seed)
        self.mismatch = rng.normal(0.0, 1.0, n_cells)
        self.noise_sigma = noise_sigma
        self._rng = np.random.default_rng((chip_seed * 7919 + 17) % (2**32))
        self.age_years = 0.0

    def read(self, temp_c: float = 25.0) -> np.ndarray:
        sigma = self.noise_sigma * (1.0 + 0.012 * abs(temp_c - 25.0))
        drift = 0.03 * self.age_years * np.sign(self.mismatch)  # ageing pushes cells *towards* 0 margin
        v = self.mismatch - drift + self._rng.normal(0.0, sigma, self.mismatch.shape)
        return (v > 0).astype(np.uint8)


class SramDumpPuf:
    """Real hardware: reads a raw power-up dump (bytes) produced by a helper MCU / external SRAM."""

    def __init__(self, reader) -> None:
        self.reader = reader  # callable() -> bytes

    def read(self, temp_c: float = 25.0) -> np.ndarray:
        return np.unpackbits(np.frombuffer(self.reader(), np.uint8))


# ============================================================================ fuzzy extractor
@dataclass
class HelperData:
    """Public. Reveals which cells are used and the code offset, not the key."""
    cells: list[int]          # indices of the stable cells used (KEY_BITS * REP of them)
    offset: str               # hex of (reference bits XOR codeword)
    key_check: str            # SHA-256 of the key, truncated: detects a wrong reconstruction
    rep: int = REP
    version: int = 1

    def to_json(self) -> str:
        return json.dumps(self.__dict__)

    @classmethod
    def from_json(cls, s: str) -> "HelperData":
        return cls(**json.loads(s))


def _pack(bits: np.ndarray) -> str:
    return np.packbits(bits).tobytes().hex()


def _unpack(hexs: str, n: int) -> np.ndarray:
    return np.unpackbits(np.frombuffer(bytes.fromhex(hexs), np.uint8))[:n]


def enrol(puf, reads: int = ENROL_READS, temps=(0.0, 25.0, 60.0), rng=None) -> tuple[bytes, HelperData]:
    """Factory enrolment: many reads across temperatures, keep only cells that never flipped."""
    rng = rng or np.random.default_rng(int.from_bytes(os.urandom(4), "little"))
    samples = np.array([puf.read(temps[i % len(temps)]) for i in range(reads)])
    ones = samples.mean(0)
    stable = np.where((ones == 0.0) | (ones == 1.0))[0]
    need = KEY_BITS * REP
    if len(stable) < need:
        raise RuntimeError(f"only {len(stable)} stable cells, need {need}")
    cells = np.sort(rng.choice(stable, need, replace=False))
    ref = (ones[cells] > 0.5).astype(np.uint8)
    secret = rng.integers(0, 2, KEY_BITS, dtype=np.uint8)
    codeword = np.repeat(secret, REP)
    key = _kdf(secret)
    helper = HelperData(cells.tolist(), _pack(ref ^ codeword), hashlib.sha256(key).hexdigest()[:16])
    return key, helper


def _kdf(secret_bits: np.ndarray) -> bytes:
    return hashlib.sha256(b"guardian-drive-puf-v1" + np.packbits(secret_bits).tobytes()).digest()


def reconstruct(puf, helper: HelperData, temp_c: float = 25.0) -> bytes | None:
    """Boot-time key recovery. Returns None if too many bits flipped (key check fails)."""
    n = len(helper.cells)
    bits = puf.read(temp_c)[np.array(helper.cells)]
    noisy_codeword = bits ^ _unpack(helper.offset, n)
    secret = (noisy_codeword.reshape(-1, helper.rep).sum(1) > helper.rep // 2).astype(np.uint8)
    key = _kdf(secret)
    if not hmac.compare_digest(hashlib.sha256(key).hexdigest()[:16], helper.key_check):
        return None
    return key


# ============================================================================ identity & attestation
class PufIdentity:
    """Ed25519 identity whose private key exists only in RAM, re-derived from the PUF at boot."""

    def __init__(self, key: bytes) -> None:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        seed = hmac.new(key, b"ed25519-identity", hashlib.sha256).digest()
        self._sk = Ed25519PrivateKey.from_private_bytes(seed)
        self.evidence_seed = hmac.new(key, b"evidence-signing", hashlib.sha256).digest()

    def public_key(self) -> bytes:
        from cryptography.hazmat.primitives import serialization
        return self._sk.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)

    def device_id(self) -> str:
        return "gd-" + hashlib.sha256(self.public_key()).hexdigest()[:16]

    def attest(self, nonce: bytes, firmware_hash: str) -> dict:
        ts = int(time.time())
        msg = _attest_msg(nonce, firmware_hash, ts)
        return {"device_id": self.device_id(), "firmware": firmware_hash, "ts": ts,
                "sig": self._sk.sign(msg).hex()}


def _attest_msg(nonce: bytes, firmware_hash: str, ts: int) -> bytes:
    return b"GD-ATTEST|" + nonce + b"|" + firmware_hash.encode() + b"|" + str(ts).encode()


def verify_attestation(public_key: bytes, nonce: bytes, report: dict, expected_firmware: str | None = None,
                       max_age_s: int = 60) -> tuple[bool, str]:
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    if expected_firmware and report.get("firmware") != expected_firmware:
        return False, "firmware hash differs from the approved build"
    if abs(time.time() - int(report.get("ts", 0))) > max_age_s:
        return False, "stale attestation"
    try:
        Ed25519PublicKey.from_public_bytes(public_key).verify(
            bytes.fromhex(report["sig"]), _attest_msg(nonce, report["firmware"], int(report["ts"])))
    except (InvalidSignature, KeyError, ValueError):
        return False, "bad signature - not the enrolled device"
    return True, "ok"


def firmware_hash(root: Path) -> str:
    """SHA-256 over the installed Python package (sorted paths + contents)."""
    h = hashlib.sha256()
    for p in sorted(Path(root).rglob("*.py")):
        h.update(str(p.relative_to(root)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()


# ============================================================================ evaluation
def evaluate(n_chips: int = 20, reads: int = 40, temps=(-20.0, 0.0, 25.0, 60.0, 85.0), seed: int = 1) -> dict:
    """Reliability, uniqueness and key-failure metrics for the emulated PUF + fuzzy extractor."""
    chips = [EmulatedSramPuf(seed * 1000 + i) for i in range(n_chips)]
    ref = [c.read(25.0) for c in chips]
    # reliability: fractional Hamming distance between reads of the same chip
    intra = {t: float(np.mean([np.mean(c.read(t) != r) for c, r in zip(chips, ref) for _ in range(5)]))
             for t in temps}
    # uniqueness: pairwise distance between chips
    inter = [np.mean(ref[i] != ref[j]) for i in range(n_chips) for j in range(i + 1, n_chips)]
    aliasing = np.mean(ref, axis=0)
    rng = np.random.default_rng(seed)
    fails = {t: 0 for t in temps}
    keys = []
    for c in chips:
        key, helper = enrol(c, rng=rng)
        keys.append(key)
        for t in temps:
            for _ in range(reads):
                if reconstruct(c, helper, t) != key:
                    fails[t] += 1
    # aged chips (5 years of drift) - still the same key?
    aged_fail = 0
    for c in chips:
        key, helper = enrol(c, rng=rng)
        c.age_years = 5.0
        aged_fail += sum(reconstruct(c, helper, t) != key for t in temps for _ in range(10))
        c.age_years = 0.0
    # a clone (another chip) given the stolen helper data must not recover the key
    k0, h0 = enrol(chips[0], rng=rng)
    clone_success = sum(reconstruct(c, h0) == k0 for c in chips[1:] for _ in range(10))
    total = n_chips * reads
    return {
        "chips": n_chips, "cells": N_CELLS, "key_bits": KEY_BITS, "repetition": REP,
        "intra_distance_pct": {str(int(t)): round(100 * v, 2) for t, v in intra.items()},
        "inter_distance_pct": {"mean": round(100 * float(np.mean(inter)), 2),
                               "min": round(100 * float(np.min(inter)), 2),
                               "max": round(100 * float(np.max(inter)), 2)},
        "bit_aliasing_pct": {"mean": round(100 * float(aliasing.mean()), 2),
                             "std": round(100 * float(aliasing.std()), 2)},
        "key_failure_rate": {str(int(t)): fails[t] / total for t in temps},
        "aged_5y_failures": f"{aged_fail}/{n_chips * len(temps) * 10}",
        "clone_key_recoveries": f"{clone_success}/{(n_chips - 1) * 10}",
        "unique_keys": len(set(keys)) == n_chips,
    }
