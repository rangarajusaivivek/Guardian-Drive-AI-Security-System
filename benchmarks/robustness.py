"""v4 benchmark: how robust is the person detector to real-world image corruption and to an
adversarial patch?

Data: OpenCV's public pedestrian clip (vtest.avi, 795 frames, 768x576) - the same clip used for
the v1 detector benchmark. Labels are pseudo-labels: the detector's own confident (>= 0.5) person
boxes on the clean frame. So the numbers measure *degradation relative to clean*, not absolute
accuracy.

1. Corruptions at 3 severities: sensor noise, motion blur, low light, JPEG compression, fog
   (contrast loss), and a defocused + noisy "cheap camera at night" combination.
   Also tests a cheap defence: CLAHE low-light enhancement before detection.
2. Black-box adversarial patch: square-attack style random search over a 56x56 patch placed on a
   person's torso, using only the detector's output score (no gradients) and a query budget.
   This is a *digital* upper bound on the attacker, not a printed physical patch.

Writes benchmarks/results/robustness.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from guardian_drive.vision.detector import TFLiteDetector  # noqa: E402

N_FRAMES = 60


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def corrupt(img, kind, sev, rng):
    f = img.astype(np.float32)
    if kind == "noise":
        f += rng.normal(0, [12, 28, 50][sev], f.shape)
    elif kind == "motion_blur":
        k = [7, 15, 25][sev]
        ker = np.zeros((k, k), np.float32)
        ker[k // 2] = 1.0 / k
        f = cv2.filter2D(f, -1, ker)
    elif kind == "low_light":
        g = [0.4, 0.2, 0.1][sev]
        f = f * g + rng.normal(0, 3 + 4 * sev, f.shape)  # dark + read noise
    elif kind == "jpeg":
        q = [25, 10, 5][sev]
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    elif kind == "fog":
        a = [0.6, 0.4, 0.25][sev]
        f = f * a + 200 * (1 - a)
    elif kind == "night_cheap_cam":
        g = [0.35, 0.2, 0.12][sev]
        f = cv2.GaussianBlur(f, (0, 0), 1.0 + sev) * g + rng.normal(0, 6 + 5 * sev, f.shape)
        f = cv2.cvtColor(cv2.cvtColor(np.clip(f, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY),
                         cv2.COLOR_GRAY2BGR).astype(np.float32)
    return np.clip(f, 0, 255).astype(np.uint8)


def clahe(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def people(det, img, thr):
    return [d for d in det.detect(img) if d.label == "person" and d.score >= thr]


def recall(det, frames, labels, transform, thr=0.4):
    hit = tot = fp = 0
    for img, gt in zip(frames, labels):
        pred = people(det, transform(img), thr)
        used = set()
        for g in gt:
            tot += 1
            best = max(range(len(pred)), key=lambda i: iou(g, pred[i].box), default=None)
            if best is not None and best not in used and iou(g, pred[best].box) >= 0.5:
                hit += 1
                used.add(best)
        fp += len(pred) - len(used)
    return hit / max(1, tot), fp / len(frames)


def patch_attack(det, img, box, queries=300, size=56, rng=None, thr=0.5):
    """Minimise the best person score overlapping `box` by random search on a patch."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h)
    cx, cy = (x1 + x2) // 2, y1 + (y2 - y1) // 3            # torso
    s = min(size, max(16, (x2 - x1)))
    px, py = max(0, cx - s // 2), max(0, cy - s // 2)
    patch = rng.integers(0, 256, (s, s, 3)).astype(np.uint8)

    def loss(p):
        a = img.copy()
        a[py:py + s, px:px + s] = p[: a.shape[0] - py, : a.shape[1] - px]
        sc = [d.score for d in det.detect(a) if d.label == "person" and iou(d.box, box) > 0.3]
        return max(sc, default=0.0)

    best = loss(patch)
    for q in range(1, queries + 1):
        if best < thr:
            return True, q, best, s
        cand = patch.copy()
        k = max(2, int(s * (0.5 if q < queries / 3 else 0.25)))
        ox, oy = rng.integers(0, s - k + 1, 2)
        cand[oy:oy + k, ox:ox + k] = rng.integers(0, 256, 3)
        l = loss(cand)
        if l < best:
            best, patch = l, cand
    return best < thr, queries, best, s


def main() -> None:
    t0 = time.time()
    det = TFLiteDetector(ROOT / "models" / "ssd_mobilenet_v2_coco_quant_postprocess.tflite",
                         ROOT / "models" / "coco_labels.txt", 0.3, 4, ["person"])
    cap = cv2.VideoCapture(str(ROOT / "benchmarks" / "data" / "vtest.avi"))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for i in np.linspace(0, total - 1, N_FRAMES).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if ok:
            frames.append(f)
    labels = [[d.box for d in people(det, f, 0.5)] for f in frames]
    n_people = sum(map(len, labels))
    rng = np.random.default_rng(0)

    clean_r, clean_fp = recall(det, frames, labels, lambda x: x)
    res = {"clean": {"recall": round(clean_r, 3), "fp_per_frame": round(clean_fp, 2)}, "corruptions": {}}
    for kind in ("noise", "motion_blur", "low_light", "jpeg", "fog", "night_cheap_cam"):
        res["corruptions"][kind] = []
        for sev in range(3):
            r, fp = recall(det, frames, labels, lambda x, k=kind, s=sev: corrupt(x, k, s, rng))
            row = {"severity": sev + 1, "recall": round(r, 3), "fp_per_frame": round(fp, 2)}
            if kind in ("low_light", "night_cheap_cam", "fog"):
                r2, fp2 = recall(det, frames, labels, lambda x, k=kind, s=sev: clahe(corrupt(x, k, s, rng)))
                row["with_clahe"] = {"recall": round(r2, 3), "fp_per_frame": round(fp2, 2)}
            res["corruptions"][kind].append(row)
            print(kind, row, flush=True)

    # adversarial patch on up to 20 confident people (one per frame)
    attempts = []
    for f, gt in zip(frames, labels):
        if gt and len(attempts) < 20:
            ok, q, best, s = patch_attack(det, f, gt[0], rng=rng)
            attempts.append({"success": bool(ok), "queries": q, "final_score": round(best, 3), "patch_px": s})
            print("attack", attempts[-1], flush=True)
    succ = [a for a in attempts if a["success"]]
    # control: a random (non-optimised) patch of the same size
    ctrl = 0
    for f, gt in zip(frames, labels):
        if gt and ctrl < 20:
            ok, *_ = patch_attack(det, f, gt[0], queries=0, rng=rng)
            res.setdefault("_ctrl", []).append(ok)
            ctrl += 1
    rand_rate = float(np.mean(res.pop("_ctrl")))
    res["adversarial_patch"] = {
        "attempts": len(attempts), "query_budget": 300,
        "success_rate": round(len(succ) / max(1, len(attempts)), 3),
        "median_queries_when_successful": int(np.median([a["queries"] for a in succ])) if succ else None,
        "random_patch_success_rate": round(rand_rate, 3),
        "mean_patch_px": round(float(np.mean([a["patch_px"] for a in attempts])), 1),
        "note": "patch side = min(56 px, person width); people in this clip are ~20-40 px wide",
        "details": attempts,
    }
    res["setup"] = {"frames": len(frames), "pseudo_label_people": n_people, "match_iou": 0.5,
                    "detect_threshold": 0.4, "model": "SSD-MobileNet v2 COCO int8 (LiteRT)",
                    "labels": "pseudo-labels = detector's confident boxes on clean frames"}
    res["runtime_s"] = round(time.time() - t0, 1)
    (ROOT / "benchmarks" / "results" / "robustness.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "corruptions"}, indent=1)[:1500])


if __name__ == "__main__":
    main()
