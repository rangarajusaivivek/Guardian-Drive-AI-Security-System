"""Train / evaluate the glass-break classifier on ESC-50 and test the alarm detector for false alarms.

ESC-50 (K. J. Piczak, "ESC: Dataset for Environmental Sound Classification", ACM MM 2015; CC BY-NC 3.0):
2000 five-second real recordings, 50 classes, 40 of them glass breaking. Used here for evaluation and
training only; no audio is redistributed.

    git clone https://github.com/karolpiczak/ESC-50 esc50
    python benchmarks/train_glass_model.py --data esc50

* Glass: gradient-boosted trees on log-mel statistics of the loudest 1 s of each clip, evaluated with
  the dataset's official 5-fold split (the threshold is chosen with inner out-of-fold predictions on the
  training folds only). The shipped model (models/glass_gbm.json) is trained on all folds.
* Alarm patterns (smoke T3 / CO T4): ESC-50 has no smoke alarms, so this measures only false alarms -
  how often the pattern detector fires on 2000 real everyday / environmental sounds (sirens, alarm
  clocks, birds, ...). Detection is verified on synthesised standard patterns in the unit tests.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from guardian_drive.audio import GLASS_FEATURES, SR, AlarmPatternDetector, glass_features  # noqa: E402
from guardian_drive.vision.fall_model import FallClassifier, export_gbm  # noqa: E402


# Windows per clip used for training. 1 (the loudest second) gave the best cross-validated AUC (0.975);
# 3 windows was tried and was worse (AUC 0.945, recall 30%) - see docs/RESULTS.md.
WINDOWS = 1


def load_wav(path: Path) -> np.ndarray:
    import wave
    from scipy.signal import resample_poly
    with wave.open(str(path)) as w:
        sr, n, ch, sw = w.getframerate(), w.getnframes(), w.getnchannels(), w.getsampwidth()
        raw = np.frombuffer(w.readframes(n), dtype={1: np.int8, 2: np.int16, 4: np.int32}[sw]).astype(np.float64)
    x = raw.reshape(-1, ch).mean(1) / float(2 ** (8 * sw - 1))
    if sr != SR:
        g = np.gcd(SR, sr)
        x = resample_poly(x, SR // g, sr // g)
    return x


def loudest_window(x: np.ndarray, win: int = SR, hop: int = SR // 4) -> np.ndarray:
    if len(x) <= win:
        return np.pad(x, (0, win - len(x)))
    best, best_e = x[:win], -1.0
    for k in range(0, len(x) - win + 1, hop):
        e = float(np.mean(x[k:k + win] ** 2))
        if e > best_e:
            best, best_e = x[k:k + win], e
    return best


def loudest_windows(x: np.ndarray, k: int = 3, win: int = SR, hop: int = SR // 4) -> list[np.ndarray]:
    """The k most energetic, non-overlapping 1 s windows (glass events are short; this gives the
    classifier several views of each clip and matches how the robot scores sliding windows)."""
    if len(x) <= win:
        return [np.pad(x, (0, win - len(x)))]
    starts = list(range(0, len(x) - win + 1, hop))
    energy = [float(np.mean(x[s:s + win] ** 2)) for s in starts]
    chosen = []
    for i in np.argsort(energy)[::-1]:
        if all(abs(starts[i] - c) >= win for c in chosen):
            chosen.append(starts[i])
        if len(chosen) == k:
            break
    return [x[c:c + win] for c in chosen]


def featurise(args):
    path, = args
    x = load_wav(path)
    alarm = AlarmPatternDetector()
    fired = None
    for k in range(0, len(x), SR // 2):
        fired = alarm.feed(x[k:k + SR // 2]) or fired
    wins = loudest_windows(x, k=WINDOWS)
    while len(wins) < WINDOWS:
        wins.append(wins[-1])
    return np.stack([glass_features(w) for w in wins]), fired


def fit(X, y, seed=0):
    """X: (clips, windows, features). Every window of a glass clip is a positive example."""
    from sklearn.ensemble import GradientBoostingClassifier
    Xw = X.reshape(-1, X.shape[-1])
    yw = np.repeat(y, X.shape[1])
    w = np.where(yw == 1, (yw == 0).sum() / max(1, (yw == 1).sum()), 1.0)
    return GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.08, subsample=0.8,
                                      random_state=seed).fit(Xw, yw, sample_weight=w)


def clip_proba(model, X) -> np.ndarray:
    p = model.predict_proba(X.reshape(-1, X.shape[-1]))[:, 1].reshape(X.shape[0], X.shape[1])
    return p.max(1)


def pick_threshold(X, y, folds) -> float:
    """Out-of-fold probabilities within the training folds -> threshold with best F1."""
    oof = np.zeros(len(y))
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        oof[te] = clip_proba(fit(X[tr], y[tr]), X[te])
    best_t, best_f1 = 0.5, -1
    for t in np.arange(0.3, 0.99, 0.01):
        p = oof >= t
        tp, fp, fn = (p & (y == 1)).sum(), (p & (y == 0)).sum(), (~p & (y == 1)).sum()
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1
    return best_t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    data = Path(args.data)
    rows = list(csv.DictReader(open(data / "meta/esc50.csv")))
    cache = ROOT / f"benchmarks/data/esc50_features_k{WINDOWS}.npz"
    if cache.is_file():
        d = np.load(cache, allow_pickle=False)
        X, fired = d["X"], d["fired"]
    else:
        with Pool(args.workers) as pool:
            out = pool.map(featurise, [(data / "audio" / r["filename"],) for r in rows], chunksize=20)
        X = np.array([o[0] for o in out])
        fired = np.array([o[1] or "" for o in out])
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, X=X, fired=fired)
    y = np.array([r["category"] == "glass_breaking" for r in rows], dtype=int)
    folds = np.array([int(r["fold"]) for r in rows])
    cats = np.array([r["category"] for r in rows])

    from sklearn.metrics import roc_auc_score
    oof_p = np.zeros(len(y))
    oof_pred = np.zeros(len(y), bool)
    thresholds = []
    for f in range(1, 6):
        tr, te = folds != f, folds == f
        thr = pick_threshold(X[tr], y[tr], folds[tr])
        m = fit(X[tr], y[tr])
        oof_p[te] = clip_proba(m, X[te])
        oof_pred[te] = oof_p[te] >= thr
        thresholds.append(thr)
    tp = int((oof_pred & (y == 1)).sum()); fn = int((~oof_pred & (y == 1)).sum())
    fp = int((oof_pred & (y == 0)).sum()); tn = int((~oof_pred & (y == 0)).sum())
    fp_cats = collections.Counter(cats[oof_pred & (y == 0)]).most_common(8)
    res = {"glass": {"clips": len(y), "glass_clips": int(y.sum()), "auc": round(float(roc_auc_score(y, oof_p)), 3),
                     "tp": tp, "fn": fn, "fp": fp, "tn": tn,
                     "recall": round(tp / max(1, tp + fn), 3), "precision": round(tp / max(1, tp + fp), 3),
                     "false_alarm_rate_pct": round(100 * fp / max(1, fp + tn), 2),
                     "fold_thresholds": [round(t, 2) for t in thresholds], "false_alarm_categories": fp_cats}}
    final_thr = float(np.median(thresholds))
    final = fit(X, y)
    model = export_gbm(final, final_thr, features=GLASS_FEATURES,
                       meta={"dataset": "ESC-50 (CC BY-NC 3.0)", "cv": res["glass"]})
    (ROOT / "models/glass_gbm.json").write_text(json.dumps(model, separators=(",", ":")))
    # sanity: our JSON evaluator reproduces sklearn on a few clips
    j = FallClassifier(model, features=GLASS_FEATURES)
    Xf = X.reshape(-1, X.shape[-1])[:20]
    assert np.allclose([j.proba(x) for x in Xf], final.predict_proba(Xf)[:, 1], atol=1e-5)

    alarm_fp = collections.Counter(cats[fired != ""])
    res["alarm_pattern"] = {"clips": len(y), "fired_on": int((fired != "").sum()),
                            "false_alarm_rate_pct": round(100 * float((fired != "").mean()), 2),
                            "by_category": dict(alarm_fp.most_common(10)),
                            "note": "ESC-50 contains no smoke/CO alarms: every firing here is a false alarm"}
    (ROOT / "benchmarks/results/sound_events.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
