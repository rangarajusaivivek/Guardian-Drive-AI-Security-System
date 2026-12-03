"""Evaluate Guardian Drive's care mode on the GMDCSA-24 fall dataset (real videos).

GMDCSA-24 (MIT licence): 160 clips, 4 subjects. The paper's abstract says 81 falls / 79 ADL; the
release's clip labels used here give 79 falls and 81 activities of daily living. 4 subjects,
3 homes, laptop webcam. Hard negatives include lying down on a bed, sleeping, picking things
up and push-ups.  https://github.com/ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos
Cite: E. Alam, A. Sufian, P. Dutta, M. Leo, I. A. Hameed, "GMDCSA-24: A dataset for human fall
detection in videos", Data in Brief 57 (2024) 110892.

    git clone https://github.com/ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos gmd
    python benchmarks/fall_dataset_eval.py --data gmd

Stage 1 runs the real pipeline pieces (SSD-MobileNet detector, tracker, MoveNet pose) on every clip
at 10 detections/s - the same rate as the robot - and caches per-frame person boxes and torso
angles. Stage 2 replays Guardian Drive's FallDetector logic on the cache, so parameters can be
tuned on subjects 1-2 and tested on subjects 3-4 without re-running the networks.
No video frames are stored or published; only aggregate metrics.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DET_HZ = 10.0
FALL_RE = re.compile(r"Fall(?:ing)?[^\[\];]*\[\s*([\d.]+)\s*to\s*([\d.]+)\s*\]", re.I)


def load_clips(data: Path) -> list[dict]:
    clips = []
    for subj in sorted(data.glob("Subject *")):
        for kind in ("Fall", "ADL"):
            meta = {}
            csv_path = subj / f"{kind}.csv"
            if csv_path.is_file():
                with open(csv_path, newline="", encoding="utf-8", errors="replace") as fh:
                    for row in csv.reader(fh):
                        if row and row[0].strip().endswith(".mp4"):
                            meta[row[0].strip()] = ",".join(row[1:])
            for v in sorted((subj / kind).glob("*.mp4")):
                info = meta.get(v.name, "")
                m = FALL_RE.search(info) if kind == "Fall" else None
                clips.append({"path": str(v), "subject": int(subj.name.split()[-1]), "fall": kind == "Fall",
                              "fall_start": float(m.group(1)) if m else None, "desc": info[:160]})
    return clips


# ----------------------------------------------------------------------------- stage 1
_det = _pose = None


def _init(threads: int) -> None:
    global _det, _pose
    from guardian_drive.vision import TFLiteDetector
    from guardian_drive.vision.posture import PoseEstimator
    _det = TFLiteDetector(ROOT / "models/ssd_mobilenet_v2_coco_quant_postprocess.tflite",
                          ROOT / "models/coco_labels.txt", 0.5, threads, ["person"])
    _pose = PoseEstimator(ROOT / "models/movenet_single_pose_lightning_ptq.tflite", threads=threads)


def extract(clip: dict) -> dict:
    from guardian_drive.vision import Tracker
    cap = cv2.VideoCapture(clip["path"])
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    tracker = Tracker(new_track_confidence=0.5)
    frames, idx, next_t = [], 0, 0.0
    w = h = None
    while True:
        ok, f = cap.read()
        if not ok:
            break
        t = idx / fps
        idx += 1
        if t + 1e-6 < next_t:
            continue
        next_t += 1.0 / DET_HZ
        if f.shape[1] != 640:
            f = cv2.resize(f, (640, int(f.shape[0] * 640 / f.shape[1])))
        h, w = f.shape[:2]
        dets = _det.detect(f)
        tracker.update(dets, t)
        people = []
        for d in sorted((d for d in dets if d.track_id is not None), key=lambda d: -d.area)[:3]:
            p = _pose.estimate(f, d.box)
            people.append({"id": d.track_id, "box": [round(x, 4) for x in d.box], "score": round(d.score, 3),
                           "angle": None if p.torso_angle is None else round(p.torso_angle, 1)})
        frames.append({"t": round(t, 3), "people": people})
    return {**clip, "w": w, "h": h, "frames": frames}


# ----------------------------------------------------------------------------- stage 2
def replay(clip: dict, params: dict, model=None) -> dict:
    from guardian_drive.vision import Detection
    from guardian_drive.vision.posture import FallDetector, box_lying

    lying_angle, box_ratio = params["lying_angle"], params["box_ratio"]

    class Cached(FallDetector):
        def _classify(self, frame, det, w, h):
            a = det.extra.get("angle")
            if a is not None and params["use_pose"]:
                return a >= lying_angle, "pose", a
            return box_lying(det.box, w, h, box_ratio), "box", None

    fd = Cached(None, lying_angle=lying_angle, confirm_frames=params["confirm"],
                fall_window_seconds=params["window"], drop_fraction=params["drop"], box_ratio=box_ratio,
                model=model)
    fd.pose = object()  # truthy: route through _classify for every person
    frame = np.zeros((clip["h"] or 360, clip["w"] or 640, 1), np.uint8)
    first_fall = None
    lying_end = False
    max_prob = 0.0
    for fr in clip["frames"]:
        dets = [Detection("person", p["score"], tuple(p["box"]), p["id"], {"angle": p["angle"]}) for p in fr["people"]]
        states = fd.update(frame, dets, fr["t"])
        for st in states.values():
            max_prob = max(max_prob, st.fall_prob)
            if st.fell_at is not None and first_fall is None:
                first_fall = st.fell_at
        lying_end = any(s.lying for s in states.values())
    return {"pred": first_fall is not None, "t_fall": first_fall, "lying_end": lying_end, "max_prob": max_prob}


def metrics(clips: list[dict], params: dict) -> dict:
    tp = fp = tn = fn = 0
    lat = []
    for c in clips:
        r = replay(c, params)
        if c["fall"]:
            if r["pred"]:
                tp += 1
                if c["fall_start"] is not None:
                    lat.append(r["t_fall"] - c["fall_start"])
            else:
                fn += 1
        else:
            fp += r["pred"]
            tn += not r["pred"]
    sens = tp / max(1, tp + fn)
    spec = tn / max(1, tn + fp)
    prec = tp / max(1, tp + fp)
    f1 = 2 * prec * sens / max(1e-9, prec + sens)
    return {"tp": tp, "fn": fn, "tn": tn, "fp": fp, "sensitivity": round(sens, 3), "specificity": round(spec, 3),
            "precision": round(prec, 3), "f1": round(f1, 3), "accuracy": round((tp + tn) / max(1, len(clips)), 3),
            "latency_median_s": round(float(np.median(lat)), 2) if lat else None}


DEFAULTS = {"lying_angle": 55.0, "box_ratio": 1.15, "confirm": 3, "window": 2.0, "drop": 0.25, "use_pose": True}
GRID = {"lying_angle": [45, 55, 65], "box_ratio": [0.9, 1.0, 1.15], "confirm": [2, 3],
        "window": [1.5, 2.0, 3.0], "drop": [0.15, 0.25, 0.35]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--cache", default=str(ROOT / "benchmarks/data/gmdcsa24_cache.json"))
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    cache = Path(args.cache)
    if cache.is_file():
        data = json.loads(cache.read_text())
    else:
        clips = load_clips(Path(args.data))
        print(f"{len(clips)} clips ({sum(c['fall'] for c in clips)} falls). Extracting ...", flush=True)
        t0 = time.time()
        with Pool(args.workers, initializer=_init, initargs=(max(1, 2 // args.workers),)) as pool:
            data = pool.map(extract, clips, chunksize=4)
        print(f"extracted in {time.time() - t0:.0f} s", flush=True)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(data))

    frames = sum(len(c["frames"]) for c in data)
    with_person = sum(1 for c in data for f in c["frames"] if f["people"])
    pose_ok = sum(1 for c in data for f in c["frames"] for p in f["people"] if p["angle"] is not None)
    persons = sum(1 for c in data for f in c["frames"] for p in f["people"])
    train = [c for c in data if c["subject"] in (1, 2)]
    test = [c for c in data if c["subject"] in (3, 4)]
    out = {"clips": len(data), "falls": sum(c["fall"] for c in data), "adl": sum(not c["fall"] for c in data),
           "frames_analysed": frames, "frames_with_person_pct": round(100 * with_person / max(1, frames), 1),
           "pose_confident_pct": round(100 * pose_ok / max(1, persons), 1)}

    out["default_all"] = metrics(data, DEFAULTS)
    out["default_box_only_all"] = metrics(data, {**DEFAULTS, "use_pose": False})
    out["default_test"] = metrics(test, DEFAULTS)

    best, best_score = None, -1
    keys = list(GRID)
    for combo in itertools.product(*(GRID[k] for k in keys)):
        p = {**DEFAULTS, **dict(zip(keys, combo))}
        m = metrics(train, p)
        score = m["f1"] + 0.001 * m["specificity"]  # tie-break toward fewer false alarms
        if score > best_score:
            best, best_score = p, score
    out["tuned_params"] = best
    out["tuned_train"] = metrics(train, best)
    out["tuned_test"] = metrics(test, best)

    # error analysis on the test split with tuned params
    misses, false_alarms = [], []
    for c in test:
        r = replay(c, best)
        if c["fall"] and not r["pred"]:
            misses.append(c["desc"][:110])
        if not c["fall"] and r["pred"]:
            false_alarms.append(c["desc"][:110])
    out["test_misses"] = misses
    out["test_false_alarms"] = false_alarms
    res_path = ROOT / "benchmarks/results/fall_dataset.json"
    res_path.write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k not in ("test_misses", "test_false_alarms")}, indent=1))
    print("test misses:", len(misses), "| test false alarms:", len(false_alarms))


if __name__ == "__main__":
    main()
