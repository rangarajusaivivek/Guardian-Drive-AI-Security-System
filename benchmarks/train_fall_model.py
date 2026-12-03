"""Train and evaluate the learned fall classifier on GMDCSA-24 (run fall_dataset_eval.py first for the cache).

    python benchmarks/train_fall_model.py

* Leave-subjects-out cross-validation: 2 folds (train on subjects 1+2, test on 3+4, and the reverse),
  so the model is never scored on a person it was trained on. The threshold is chosen on the training
  fold only.
* The shipped model (models/fall_gbm.json) is then trained on all four subjects. Its expected
  performance is the cross-validated number, not the (optimistic) training score.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

from guardian_drive.vision.fall_model import FEATURES, FallClassifier, export_gbm, window_features  # noqa: E402

CACHE = ROOT / "benchmarks/data/gmdcsa24_cache.json"


def track_series(clip: dict) -> dict[int, list[tuple]]:
    series: dict[int, list[tuple]] = {}
    for fr in clip["frames"]:
        for p in fr["people"]:
            series.setdefault(p["id"], []).append((fr["t"], tuple(p["box"]), p["angle"], p["score"]))
    return series


def clip_windows(clip: dict) -> list[tuple[float, int, np.ndarray]]:
    """[(t, track_id, features)] for every frame each track is present."""
    out = []
    for tid, s in track_series(clip).items():
        for i in range(len(s)):
            f = window_features(s[: i + 1], clip["w"], clip["h"], s[i][0])
            if f is not None:
                out.append((s[i][0], tid, f))
    return out


def label(clip: dict, t: float) -> int | None:
    if not clip["fall"]:
        return 0
    fs = clip["fall_start"]
    if fs is None:
        return None
    if fs + 0.3 <= t <= fs + 3.0:
        return 1
    if t < fs - 0.5:
        return 0
    return None  # on the floor after the fall, or the instant it starts: ambiguous, not trained on


def dataset(clips: list[dict]):
    X, y = [], []
    for c in clips:
        for t, _, f in clip_windows(c):
            lab = label(c, t)
            if lab is not None:
                X.append(f)
                y.append(lab)
    return np.array(X), np.array(y)


def clip_scores(model: FallClassifier, clips: list[dict]) -> list[tuple[bool, float, float | None, float | None]]:
    """Replays the robot's actual FallDetector (with the model) on each cached clip.
    Returns (is_fall, max model probability, time of the fall alert or None, annotated fall start)."""
    from fall_dataset_eval import DEFAULTS, replay
    res = []
    for c in clips:
        r = replay(c, DEFAULTS, model=model)
        res.append((c["fall"], r.get("max_prob", 0.0), r["t_fall"], c["fall_start"]))
    return res


def summarize(scores) -> dict:
    tp = sum(1 for f, _, t, _ in scores if f and t is not None)
    fn = sum(1 for f, _, t, _ in scores if f and t is None)
    fp = sum(1 for f, _, t, _ in scores if not f and t is not None)
    tn = sum(1 for f, _, t, _ in scores if not f and t is None)
    sens, spec = tp / max(1, tp + fn), tn / max(1, tn + fp)
    prec = tp / max(1, tp + fp)
    lat = [t - s for f, _, t, s in scores if f and t is not None and s is not None]
    return {"tp": tp, "fn": fn, "tn": tn, "fp": fp, "sensitivity": round(sens, 3), "specificity": round(spec, 3),
            "precision": round(prec, 3), "f1": round(2 * prec * sens / max(1e-9, prec + sens), 3),
            "accuracy": round((tp + tn) / max(1, len(scores)), 3),
            "latency_median_s": round(float(np.median(lat)), 2) if lat else None}


def fit(train: list[dict], seed: int = 0) -> FallClassifier:
    from sklearn.ensemble import GradientBoostingClassifier

    X, y = dataset(train)
    gbm = GradientBoostingClassifier(n_estimators=120, max_depth=3, learning_rate=0.08, subsample=0.8,
                                     random_state=seed)
    w = np.where(y == 1, (y == 0).sum() / max(1, (y == 1).sum()), 1.0)  # balance classes
    gbm.fit(X, y, sample_weight=w)
    model = FallClassifier(export_gbm(gbm, 0.5))
    # choose the clip-level threshold on the TRAINING clips: best F1, ties -> fewer false alarms
    best_t, best_s = 0.5, -1.0
    for thr in np.arange(0.5, 0.99, 0.02):
        model.threshold = float(thr)
        m = summarize(clip_scores(model, train))
        s = m["f1"] + 0.01 * m["specificity"]
        if s > best_s:
            best_t, best_s = float(thr), s
    model.threshold = best_t
    return model


def main() -> None:
    clips = json.loads(CACHE.read_text())
    folds = [((1, 2), (3, 4)), ((3, 4), (1, 2))]
    results, all_scores = {"folds": []}, []
    for tr_s, te_s in folds:
        train = [c for c in clips if c["subject"] in tr_s]
        test = [c for c in clips if c["subject"] in te_s]
        model = fit(train)
        sc = clip_scores(model, test)
        all_scores += sc
        results["folds"].append({"train_subjects": tr_s, "test_subjects": te_s, "threshold": round(model.threshold, 2),
                                 "test": summarize(sc)})
        print(f"train {tr_s} -> test {te_s}: {summarize(sc)}")
    results["cross_validated"] = summarize(all_scores)
    print("pooled held-out:", results["cross_validated"])

    final = fit(clips)
    X, y = dataset(clips)
    imp = None
    try:
        from sklearn.ensemble import GradientBoostingClassifier
        g = GradientBoostingClassifier(n_estimators=120, max_depth=3, learning_rate=0.08, subsample=0.8,
                                       random_state=0).fit(X, y)
        imp = dict(sorted(zip(FEATURES, (round(float(v), 3) for v in g.feature_importances_)),
                          key=lambda kv: -kv[1]))
    except Exception:
        pass
    model_json = export_gbm_from(final)
    model_json["meta"] = {"dataset": "GMDCSA-24 (MIT), 4 subjects, 160 clips", "windows": int(len(y)),
                          "positives": int(y.sum()), "cv": results["cross_validated"]}
    out = ROOT / "models" / "fall_gbm.json"
    out.write_text(json.dumps(model_json, separators=(",", ":")))
    results["final_threshold"] = round(final.threshold, 2)
    results["feature_importance"] = imp
    results["model_bytes"] = out.stat().st_size
    (ROOT / "benchmarks/results/fall_model.json").write_text(json.dumps(results, indent=2))
    print(f"model -> {out} ({out.stat().st_size // 1024} KB), threshold {final.threshold:.2f}")
    print("feature importance:", imp)


def export_gbm_from(model: FallClassifier) -> dict:
    return {"format": "guardian-drive-gbm/1", "features": FEATURES, "init": model.init,
            "learning_rate": model.lr, "threshold": model.threshold,
            "trees": [{k: v.tolist() for k, v in tr.items()} for tr in model.trees]}


if __name__ == "__main__":
    main()
