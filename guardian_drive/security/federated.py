"""v4: federated activity baseline with secure aggregation and differential privacy.

Problem: the per-home anomaly model needs days of local data before it knows what "normal" looks
like (cold start), and sending raw activity logs to a server would be a privacy disaster.

Approach: every home keeps only *sufficient statistics* of its own activity - per time-of-day bucket,
the count n, sum S and sum of outer products Q of a clipped feature vector. Homes share noisy,
masked versions of those statistics; the server only ever sees the sum over all homes.

* Clipping + Gaussian noise (the Gaussian mechanism) give each home (epsilon, delta)-differential
  privacy *per sample window* for each round.
* Pairwise additive masks (Bonawitz-style secure aggregation, simplified: no dropout recovery) hide
  each home's contribution from the server: masks cancel only in the sum.
* A new home starts from the federated prior and shrinks towards its own statistics as it collects
  data (n0 pseudo-observations), so useful detection starts on day one.

Model: per (bucket) Gaussian over the behavioural features; anomaly score = Mahalanobis distance.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np

# behavioural features (subset of security.anomaly.FEATURES) and public clipping bounds
FEATS = ["mean_people", "max_people", "new_tracks", "mean_motion", "max_motion", "mean_speed", "dwell_max"]
SCALE = np.array([3.0, 5.0, 8.0, 0.2, 0.5, 120.0, 10.0])   # public normalisation constants
CLIP = 3.0                                                 # each normalised feature clipped to [0, CLIP]
D = len(FEATS)
BUCKETS = 8                                                # 4 times of day x weekday/weekend


def bucket(hour: float, weekend: bool) -> int:
    tod = 0 if hour < 6 else 1 if hour < 12 else 2 if hour < 18 else 3
    return tod + (4 if weekend else 0)


def normalise(x: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(x, float) / SCALE, 0.0, CLIP)


class Stats:
    """Sufficient statistics per bucket: n (B,), S (B, D), Q (B, D, D)."""

    def __init__(self) -> None:
        self.n = np.zeros(BUCKETS)
        self.S = np.zeros((BUCKETS, D))
        self.Q = np.zeros((BUCKETS, D, D))

    def add(self, b: int, x: np.ndarray) -> None:
        z = normalise(x)
        self.n[b] += 1
        self.S[b] += z
        self.Q[b] += np.outer(z, z)

    def vector(self) -> np.ndarray:
        return np.concatenate([self.n, self.S.ravel(), self.Q.ravel()])

    @classmethod
    def from_vector(cls, v: np.ndarray) -> "Stats":
        s = cls()
        s.n = v[:BUCKETS].copy()
        s.S = v[BUCKETS:BUCKETS + BUCKETS * D].reshape(BUCKETS, D).copy()
        s.Q = v[BUCKETS + BUCKETS * D:].reshape(BUCKETS, D, D).copy()
        return s

    def __add__(self, other: "Stats") -> "Stats":
        return Stats.from_vector(self.vector() + other.vector())


# ============================================================================ privacy
def dp_sigma(epsilon: float, delta: float = 1e-5) -> float:
    """Gaussian-mechanism noise multiplier for L2 sensitivity 1 (classic bound, epsilon <= 1)."""
    return math.sqrt(2 * math.log(1.25 / delta)) / epsilon


def sensitivity() -> float:
    """L2 change of the stats vector when one window is added: n by 1, S by <= CLIP*sqrt(D),
    Q by <= CLIP^2 * D (Frobenius norm of an outer product z z^T = |z|^2)."""
    return math.sqrt(1 + (CLIP ** 2) * D + (CLIP ** 2 * D) ** 2)


def privatise(stats: Stats, epsilon: float | None, rng, delta: float = 1e-5) -> np.ndarray:
    v = stats.vector()
    if epsilon is None:
        return v
    return v + rng.normal(0.0, dp_sigma(epsilon, delta) * sensitivity(), v.shape)


def _pair_seed(a: int, b: int, round_id: int, secret: bytes) -> int:
    # Stand-in for an X25519-agreed pairwise secret; both clients derive the same seed.
    lo, hi = sorted((a, b))
    return int.from_bytes(hashlib.sha256(secret + f"{lo}|{hi}|{round_id}".encode()).digest()[:8], "little")


def mask(client: int, clients: list[int], vec: np.ndarray, round_id: int, secret: bytes = b"demo") -> np.ndarray:
    """Add +m_ij for j > i and -m_ij for j < i; the masks cancel in the server's sum."""
    out = vec.copy()
    for other in clients:
        if other == client:
            continue
        m = np.random.default_rng(_pair_seed(client, other, round_id, secret)).normal(0, 1e6, vec.shape)
        out += m if other > client else -m
    return out


def aggregate(masked: list[np.ndarray]) -> Stats:
    return Stats.from_vector(np.sum(masked, axis=0))


# ============================================================================ model
class BaselineModel:
    """Per-bucket Gaussian. prior = federated stats, local = this home's stats."""

    def __init__(self, local: Stats | None = None, prior: Stats | None = None, n0: float = 300.0,
                 ridge: float = 0.02) -> None:
        self.local, self.prior, self.n0, self.ridge = local or Stats(), prior, n0, ridge
        self._cache = None

    def _params(self):
        if self._cache is not None:
            return self._cache
        mus, precs = [], []
        for b in range(BUCKETS):
            n, S, Q = self.local.n[b], self.local.S[b], self.local.Q[b]
            if self.prior is not None and self.prior.n[b] > 1:
                pn = max(self.prior.n[b], 1.0)
                w = self.n0 / pn  # prior contributes n0 pseudo-observations
                n, S, Q = n + w * pn, S + w * self.prior.S[b], Q + w * self.prior.Q[b]
            if n < 2:
                mus.append(None)
                precs.append(None)
                continue
            mu = S / n
            cov = Q / n - np.outer(mu, mu)
            cov = (cov + cov.T) / 2
            w_, v_ = np.linalg.eigh(cov)
            cov = (v_ * np.maximum(w_, 0)) @ v_.T + self.ridge * np.eye(D)  # DP noise can break PSD
            mus.append(mu)
            precs.append(np.linalg.inv(cov))
        self._cache = (mus, precs)
        return self._cache

    def score(self, b: int, x: np.ndarray) -> float:
        mus, precs = self._params()
        if mus[b] is None:
            return float("nan")
        d = normalise(x) - mus[b]
        return float(math.sqrt(max(0.0, d @ precs[b] @ d)))


def run_round(home_stats: list[Stats], epsilon: float | None, rng, round_id: int = 1) -> Stats:
    """One federated round: each home privatises and masks; the server sums."""
    ids = list(range(len(home_stats)))
    masked = [mask(i, ids, privatise(s, epsilon, rng), round_id) for i, s in zip(ids, home_stats)]
    return aggregate(masked)
