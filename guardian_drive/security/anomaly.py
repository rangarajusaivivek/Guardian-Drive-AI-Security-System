"""Activity anomaly detection with an Isolation Forest.

Rules catch the threats you can name in advance. This model catches the ones
you can't: it learns what normal activity looks like for *this* camera
(how many people, how much motion, how fast things move, at what time of day)
and flags windows of activity that don't fit - e.g. lots of movement at 3 a.m.
in a room that is always still at night.

Each window (default 60 s) becomes one feature vector:
    hour_sin, hour_cos, weekend,
    mean_people, max_people, new_tracks,
    mean_motion, max_motion, mean_speed, dwell_max

The model trains itself once `min_training_samples` normal windows exist and
retrains periodically; samples persist across restarts in data/anomaly/.
"""
from __future__ import annotations

import json
import logging
import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

FEATURES = ["hour_sin", "hour_cos", "weekend", "mean_people", "max_people", "new_tracks",
            "mean_motion", "max_motion", "mean_speed", "dwell_max"]


@dataclass
class AnomalyResult:
    window_end: float
    features: dict[str, float]
    score: float          # higher = more unusual (0 = typical)
    anomalous: bool
    trained: bool


class ActivityWindow:
    """Accumulates per-frame observations into one feature vector."""

    def __init__(self) -> None:
        self.reset(time.time())

    def reset(self, start: float) -> None:
        self.start = start
        self.frames = 0
        self.people_sum = 0
        self.people_max = 0
        self.track_ids: set[int] = set()
        self.motion_sum = 0.0
        self.motion_max = 0.0
        self.speed_sum = 0.0
        self.speed_n = 0
        self.dwell_max = 0.0

    def observe(self, people: int, track_ids, motion: float, speeds, dwell: float) -> None:
        self.frames += 1
        self.people_sum += people
        self.people_max = max(self.people_max, people)
        self.track_ids.update(track_ids)
        self.motion_sum += motion
        self.motion_max = max(self.motion_max, motion)
        for s in speeds:
            self.speed_sum += s
            self.speed_n += 1
        self.dwell_max = max(self.dwell_max, dwell)

    def features(self, at: float) -> dict[str, float]:
        lt = time.localtime(at)
        hour = lt.tm_hour + lt.tm_min / 60
        n = max(1, self.frames)
        return {
            "hour_sin": math.sin(2 * math.pi * hour / 24),
            "hour_cos": math.cos(2 * math.pi * hour / 24),
            "weekend": 1.0 if lt.tm_wday >= 5 else 0.0,
            "mean_people": self.people_sum / n,
            "max_people": float(self.people_max),
            "new_tracks": float(len(self.track_ids)),
            "mean_motion": self.motion_sum / n,
            "max_motion": self.motion_max,
            "mean_speed": self.speed_sum / max(1, self.speed_n),
            "dwell_max": min(self.dwell_max, 600.0) / 60.0,
        }


class AnomalyModel:
    def __init__(self, data_dir: Path, window_seconds: float = 60, min_samples: int = 120,
                 contamination: float = 0.03, retrain_every: int = 60) -> None:
        self.dir = Path(data_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.samples_path = self.dir / "samples.jsonl"
        self.model_path = self.dir / "model.joblib"
        self.window_seconds = window_seconds
        self.min_samples = min_samples
        self.contamination = contamination
        self.retrain_every = retrain_every
        self.window = ActivityWindow()
        self.model = None
        self._since_train = 0
        self._lock = threading.Lock()
        self.last_result: AnomalyResult | None = None
        self._n_samples = self._count_samples()
        self._load()

    # -- persistence ---------------------------------------------------------
    def _count_samples(self) -> int:
        if not self.samples_path.exists():
            return 0
        with open(self.samples_path, encoding="utf-8") as fh:
            return sum(1 for _ in fh)

    def _load(self) -> None:
        if self.model_path.exists():
            try:
                import joblib
                self.model = joblib.load(self.model_path)
                log.info("Anomaly model loaded (%d samples on disk)", self._n_samples)
            except Exception as exc:
                log.warning("Could not load anomaly model: %s", exc)

    def load_samples(self) -> np.ndarray:
        rows = []
        if self.samples_path.exists():
            with open(self.samples_path, encoding="utf-8") as fh:
                for line in fh:
                    try:
                        d = json.loads(line)
                        rows.append([float(d[k]) for k in FEATURES])
                    except (ValueError, KeyError):
                        continue
        return np.array(rows, dtype=np.float64).reshape(-1, len(FEATURES))

    def add_sample(self, features: dict[str, float]) -> None:
        with open(self.samples_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({k: round(features[k], 5) for k in FEATURES}) + "\n")
        self._n_samples += 1

    @property
    def n_samples(self) -> int:
        return self._n_samples

    @property
    def trained(self) -> bool:
        return self.model is not None

    # -- training / scoring -----------------------------------------------------
    def train(self, X: np.ndarray | None = None) -> bool:
        from sklearn.ensemble import IsolationForest
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        import joblib

        X = self.load_samples() if X is None else X
        if len(X) < max(10, self.min_samples):
            log.info("Anomaly model: %d/%d samples - not training yet", len(X), self.min_samples)
            return False
        model = make_pipeline(
            StandardScaler(),
            IsolationForest(n_estimators=150, contamination=self.contamination, random_state=42),
        )
        model.fit(X)
        with self._lock:
            self.model = model
            self._since_train = 0
        joblib.dump(model, self.model_path)
        log.info("Anomaly model trained on %d windows", len(X))
        return True

    def score(self, features: dict[str, float]) -> tuple[float, bool]:
        with self._lock:
            model = self.model
        if model is None:
            return 0.0, False
        x = np.array([[features[k] for k in FEATURES]])
        # decision_function: positive = normal, negative = anomaly. Flip so higher = stranger.
        raw = float(-model.decision_function(x)[0])
        return raw, bool(model.predict(x)[0] == -1)

    def observe(self, now: float, **obs) -> AnomalyResult | None:
        """Feed one frame's observations; returns a result when a window closes."""
        self.window.observe(**obs)
        if now - self.window.start < self.window_seconds:
            return None
        feats = self.window.features(now)
        score, anomalous = self.score(feats)
        # Only learn from windows that look normal, so an attack doesn't become "normal".
        if not anomalous:
            self.add_sample(feats)
            self._since_train += 1
        result = AnomalyResult(now, feats, score, anomalous, self.trained)
        self.last_result = result
        self.window.reset(now)
        if (not self.trained and self._n_samples >= self.min_samples) or \
                (self.trained and self._since_train >= self.retrain_every):
            threading.Thread(target=self._safe_train, name="anomaly-train", daemon=True).start()
        return result

    def _safe_train(self) -> None:
        try:
            self.train()
        except Exception:
            log.exception("Anomaly training failed")

    def status(self) -> dict:
        r = self.last_result
        return {
            "trained": self.trained,
            "samples": self._n_samples,
            "needed": self.min_samples,
            "window_seconds": self.window_seconds,
            "last_score": round(r.score, 3) if r else None,
            "last_anomalous": r.anomalous if r else False,
        }
