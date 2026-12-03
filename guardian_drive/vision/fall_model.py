"""Learned fall classifier (v3).

A small gradient-boosted tree ensemble scores each tracked person's last 2 seconds of motion:
box shape, vertical movement, height collapse and torso angle (MoveNet). It replaces the
hand-written "upright -> lying fast" rule, which missed most falls on real video (see
docs/RESULTS.md, GMDCSA-24 evaluation).

The model ships as plain JSON (trees as arrays) and is evaluated by the code below - no pickle,
so loading a model file can never execute code. Train it with benchmarks/train_fall_model.py.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

WINDOW_S = 2.0
FEATURES = [
    "aspect_end", "aspect_max_rise", "top_drop", "bottom_shift", "center_drop_speed",
    "height_ratio", "width_ratio", "angle_end", "angle_rise", "angle_known", "presence", "score_mean",
]


def window_features(hist: list[tuple], frame_w: int, frame_h: int, now: float) -> np.ndarray | None:
    """hist: [(t, (x1,y1,x2,y2) normalised, angle_or_None, score)], oldest first. None if too little data."""
    win = [h for h in hist if now - h[0] <= WINDOW_S + 1e-6]
    if len(win) < 4:
        return None
    t = np.array([h[0] for h in win])
    b = np.array([h[1] for h in win], dtype=float)
    widths = (b[:, 2] - b[:, 0]) * frame_w
    heights = np.maximum(1e-3, (b[:, 3] - b[:, 1]) * frame_h)
    aspect = widths / heights
    top, bottom = b[:, 1], b[:, 3]
    cy = (b[:, 1] + b[:, 3]) / 2
    hmax_norm = max(1e-3, float((b[:, 3] - b[:, 1]).max()))
    angles = [h[2] for h in win]
    known = [a for a in angles if a is not None]
    a_end = next((a for a in reversed(angles) if a is not None), -1.0)
    a_min = min(known) if known else -1.0
    dt = max(1e-3, float(t[-1] - t[0]))
    vel = np.diff(cy) / np.maximum(1e-3, np.diff(t)) if len(t) > 1 else np.array([0.0])
    return np.array([
        aspect[-1],
        aspect[-1] - aspect.min(),
        (top[-1] - top.min()) / hmax_norm,
        (bottom[-1] - bottom[0]) / hmax_norm,
        float(vel.max()) / hmax_norm,
        heights[-1] / heights.max(),
        widths[-1] / max(1e-3, widths.max()),
        a_end,
        (a_end - a_min) if known else 0.0,
        len(known) / len(win),
        len(win) / max(1.0, dt * 10.0),
        float(np.mean([h[3] for h in win])),
    ], dtype=float)


STRONG_P = 0.95


def decide(prob: float, prev_hits: int, threshold: float) -> tuple[bool, int]:
    """Shared runtime/evaluation rule: fire on 2 consecutive windows >= threshold, or 1 window >= 0.95
    (a person lying on the floor is often no longer detected, so a second window may never come)."""
    hits = prev_hits + 1 if prob >= threshold else 0
    return (hits >= 2 or prob >= max(threshold, STRONG_P)), hits


class FallClassifier:
    """Binary gradient-boosted trees from JSON: p = sigmoid(init + lr * sum(tree(x)))."""

    def __init__(self, model: dict, features: list[str] | None = None) -> None:
        if model.get("features") != (features or FEATURES):
            raise ValueError("model was trained with a different feature set")
        self.init = float(model["init"])
        self.lr = float(model["learning_rate"])
        self.threshold = float(model["threshold"])
        self.meta = model.get("meta", {})
        self.trees = [{k: np.array(v) for k, v in tr.items()} for tr in model["trees"]]

    @classmethod
    def load(cls, path: Path) -> "FallClassifier":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def _tree(self, tr: dict, x: np.ndarray) -> float:
        node = 0
        left, right, feat, thr, val = tr["left"], tr["right"], tr["feature"], tr["threshold"], tr["value"]
        while left[node] != -1:
            node = left[node] if x[feat[node]] <= thr[node] else right[node]
        return float(val[node])

    def proba(self, x: np.ndarray) -> float:
        raw = self.init + self.lr * sum(self._tree(tr, x) for tr in self.trees)
        return 1.0 / (1.0 + math.exp(-raw))


def export_gbm(gbm, threshold: float, meta: dict | None = None, features: list[str] | None = None) -> dict:
    """Convert a fitted sklearn GradientBoostingClassifier (binary, log-loss) to the JSON format."""
    trees = []
    for est in gbm.estimators_[:, 0]:
        t = est.tree_
        trees.append({"left": t.children_left.tolist(), "right": t.children_right.tolist(),
                      "feature": t.feature.tolist(), "threshold": [round(float(v), 6) for v in t.threshold],
                      "value": [round(float(v), 6) for v in t.value[:, 0, 0]]})
    p = float(gbm.init_.class_prior_[1]) if hasattr(gbm.init_, "class_prior_") else 0.5
    init = math.log(p / (1 - p))
    return {"format": "guardian-drive-gbm/1", "features": features or FEATURES, "init": init,
            "learning_rate": float(gbm.learning_rate), "threshold": float(threshold),
            "trees": trees, "meta": meta or {}}
