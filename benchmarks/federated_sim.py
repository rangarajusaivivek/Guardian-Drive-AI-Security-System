"""v4 benchmark: does a federated, privacy-preserving baseline fix the anomaly model's cold start?

Synthetic homes (no public dataset has per-minute camera activity for many homes): 4 household
archetypes with different routines, per-minute activity windows with the same features as the
on-robot anomaly model, plus injected intrusions (people while away/asleep, fast movement, many new
tracks) and loitering (long dwell at odd hours).

Compared on held-out new homes, as a function of how many days of local data they have:
  * local IsolationForest  - the v1/v2 on-robot model
  * local Gaussian         - the per-bucket Gaussian on local data only
  * federated prior        - global model from 30 other homes, no local data
  * federated + local      - prior shrunk towards local stats
  * ... with DP noise at epsilon = 1 and 0.5 per round

Writes benchmarks/results/federated.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from guardian_drive.security import federated as fed  # noqa: E402

ARCHETYPES = {
    # (wake, leave, back, sleep, people_home)
    "office_couple": (6.5, 8.5, 18.0, 23.0, 2),
    "family": (6.0, 8.0, 15.5, 21.5, 4),
    "retired": (7.5, None, None, 22.0, 1),
    "night_shift": (14.0, 21.0, 7.0, 13.0, 1),   # leaves 21:00, back 07:00, sleeps 07-13 (approx.)
}


def occupancy(arch, hour, weekend, rng):
    wake, leave, back, sleep, ppl = ARCHETYPES[arch]
    jitter = rng.normal(0, 0.4)
    h = (hour + jitter) % 24
    if arch == "night_shift":
        away = (h >= leave or h < back) and not weekend
        asleep = back <= h < sleep + 1 if not weekend else 3 <= h < 11
    else:
        asleep = h >= sleep or h < wake
        away = (leave is not None and not weekend and leave <= h < back)
    return away, asleep, ppl


def window(arch, hour, weekend, rng, kind="normal"):
    away, asleep, ppl = occupancy(arch, hour, weekend, rng)
    if kind == "intrusion":
        n = rng.integers(1, 3)
        return [n * rng.uniform(0.5, 1.0), n, rng.integers(2, 6), rng.uniform(0.06, 0.15),
                rng.uniform(0.2, 0.45), rng.uniform(80, 160), rng.uniform(0.3, 2.0)]
    if kind == "loiter":
        return [rng.uniform(0.8, 1.0), 1, 1, rng.uniform(0.005, 0.02), rng.uniform(0.02, 0.06),
                rng.uniform(3, 15), rng.uniform(6, 10)]
    if away or (asleep and rng.random() > 0.03):
        return [0.0, 0, 0, rng.uniform(0, 0.003), rng.uniform(0, 0.01), 0.0, 0.0]
    if asleep:  # a night-time bathroom trip / kitchen glass of water
        return [rng.uniform(0.2, 0.6), 1, 1, rng.uniform(0.01, 0.03), rng.uniform(0.03, 0.1),
                rng.uniform(20, 50), rng.uniform(0.3, 2)]
    present = max(1, rng.binomial(ppl, 0.6))
    seen = present * rng.uniform(0.3, 0.9)
    return [seen, present, rng.integers(0, min(3, present) + 1), rng.uniform(0.01, 0.05),
            rng.uniform(0.04, 0.2), rng.uniform(15, 70), rng.uniform(0.5, 8)]


def is_odd_time(arch, hour, weekend, rng):
    away, asleep, _ = occupancy(arch, hour, weekend, rng)
    return away or asleep


def gen_home(arch, days, seed, anomalies=0):
    rng = np.random.default_rng(seed)
    X, B, H, y = [], [], [], []
    for d in range(days):
        weekend = (d % 7) >= 5
        for m in range(0, 1440):
            hour = m / 60
            X.append(window(arch, hour, weekend, rng))
            B.append(fed.bucket(hour, weekend))
            H.append((hour, weekend))
            y.append(0)
    X = np.array(X, float)
    y = np.array(y)
    if anomalies:
        idx = []
        while len(idx) < anomalies:
            i = int(rng.integers(0, len(X)))
            hour, weekend = H[i]
            if is_odd_time(arch, hour, weekend, rng) and i not in idx:
                idx.append(i)
        for k, i in enumerate(idx):
            hour, weekend = H[i]
            X[i] = window(arch, hour, weekend, rng, "intrusion" if k % 3 else "loiter")
            y[i] = 1
    return X, np.array(B), np.array(H, dtype=object), y


def stats_of(X, B, n=None):
    s = fed.Stats()
    for x, b in zip(X[:n], B[:n]):
        s.add(int(b), x)
    return s


def full_features(X, H):
    """The IsolationForest model also sees the time features, like the on-robot model."""
    hours = np.array([h for h, _ in H], float)
    wk = np.array([1.0 if w else 0.0 for _, w in H])
    return np.column_stack([np.sin(2 * np.pi * hours / 24), np.cos(2 * np.pi * hours / 24), wk, X])


def metrics(y, s):
    s = np.nan_to_num(np.asarray(s, float), nan=0.0)
    fpr, tpr, _ = roc_curve(y, s)
    return round(float(roc_auc_score(y, s)), 3), round(float(np.interp(0.01, fpr, tpr)), 3)


def main() -> None:
    t0 = time.time()
    archs = list(ARCHETYPES)
    train_homes = [(archs[i % 4], 100 + i) for i in range(30)]
    test_homes = [(archs[i % 4], 900 + i) for i in range(8)]
    fed_stats = [stats_of(*gen_home(a, 7, s)[:2]) for a, s in train_homes]

    rng = np.random.default_rng(0)
    # secure aggregation is exact (masks cancel)
    plain = sum(fed_stats[1:], fed_stats[0]).vector()
    masked = fed.run_round(fed_stats, None, rng).vector()
    secagg_err = float(np.max(np.abs(plain - masked)) / max(1.0, np.max(np.abs(plain))))
    priors = {"none": fed.run_round(fed_stats, None, rng),
              "eps1": fed.run_round(fed_stats, 1.0, rng),
              "eps0.5": fed.run_round(fed_stats, 0.5, rng)}

    local_days = [0.25, 1, 3, 7]
    rows = {k: {str(d): [] for d in local_days} for k in
            ("local_iforest", "local_gaussian", "fed_local", "fed_local_dp1", "fed_local_dp05")}
    rows["fed_prior_only"] = {"0": []}
    rows["fed_prior_only_dp1"] = {"0": []}
    per_arch = {a: [] for a in archs}
    for a, seed in test_homes:
        Xtr, Btr, Htr, _ = gen_home(a, 7, seed)
        Xte, Bte, Hte, yte = gen_home(a, 7, seed + 5000, anomalies=150)

        def score(model):
            return [model.score(int(b), x) for x, b in zip(Xte, Bte)]

        auc, tpr = metrics(yte, score(fed.BaselineModel(None, priors["none"])))
        rows["fed_prior_only"]["0"].append((auc, tpr))
        per_arch[a].append(auc)
        rows["fed_prior_only_dp1"]["0"].append(metrics(yte, score(fed.BaselineModel(None, priors["eps1"]))))
        for d in local_days:
            n = int(d * 1440)
            loc = stats_of(Xtr, Btr, n)
            rows["local_gaussian"][str(d)].append(metrics(yte, score(fed.BaselineModel(loc))))
            rows["fed_local"][str(d)].append(metrics(yte, score(fed.BaselineModel(loc, priors["none"]))))
            rows["fed_local_dp1"][str(d)].append(metrics(yte, score(fed.BaselineModel(loc, priors["eps1"]))))
            rows["fed_local_dp05"][str(d)].append(metrics(yte, score(fed.BaselineModel(loc, priors["eps0.5"]))))
            ifo = IsolationForest(n_estimators=150, contamination=0.01, random_state=42)
            ifo.fit(full_features(Xtr[:n], Htr[:n]))
            rows["local_iforest"][str(d)].append(metrics(yte, -ifo.decision_function(full_features(Xte, Hte))))

    summary = {k: {d: {"auc": round(float(np.mean([r[0] for r in v])), 3),
                       "tpr_at_1pct_fpr": round(float(np.mean([r[1] for r in v])), 3)}
                   for d, v in dd.items()} for k, dd in rows.items()}
    out = {
        "setup": {"train_homes": 30, "test_homes": 8, "archetypes": archs, "window_s": 60,
                  "test_days": 7, "anomalies_per_test_home": 150, "n0_pseudo_obs": 300,
                  "dp_delta": 1e-5, "dp_unit": "one 60 s window, per round",
                  "note": "synthetic household routines; not a public dataset"},
        "secure_aggregation_max_rel_error": secagg_err,
        "results_by_local_days": summary,
        "fed_prior_only_auc_by_archetype": {a: round(float(np.mean(v)), 3) for a, v in per_arch.items()},
        "runtime_s": round(time.time() - t0, 1),
    }
    p = ROOT / "benchmarks" / "results" / "federated.json"
    p.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
