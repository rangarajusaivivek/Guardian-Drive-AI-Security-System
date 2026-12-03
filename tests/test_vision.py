from pathlib import Path

import cv2
import numpy as np
import pytest

from guardian_drive.vision import Detection, TamperDetector, Tracker, iou
from guardian_drive.vision.detector import load_labels

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "ssd_mobilenet_v2_coco_quant_postprocess.tflite"
LABELS = ROOT / "models" / "coco_labels.txt"


def det(x, y, label="person", score=0.9, w=0.1, h=0.3):
    return Detection(label, score, (x, y, x + w, y + h))


def test_iou():
    assert iou((0, 0, 1, 1), (0, 0, 1, 1)) == pytest.approx(1)
    assert iou((0, 0, 1, 1), (2, 2, 3, 3)) == 0
    assert iou((0, 0, 2, 2), (1, 1, 3, 3)) == pytest.approx(1 / 7)


def test_tracker_keeps_ids_while_object_moves():
    t = Tracker()
    ids = set()
    for i in range(20):
        d = det(0.1 + i * 0.01, 0.4)
        t.update([d], now=i * 0.1)
        ids.add(d.track_id)
    assert len(ids) == 1
    tr = t.tracks[ids.pop()]
    assert tr.age == pytest.approx(1.9)
    assert tr.speed() > 0


def test_tracker_separates_two_people_and_ages_out():
    t = Tracker(max_misses=2)
    a, b = det(0.1, 0.4), det(0.7, 0.4)
    t.update([a, b], now=0)
    assert a.track_id != b.track_id
    for i in range(1, 5):
        t.update([], now=i)
    assert not t.tracks


def test_weak_detection_extends_but_never_starts_a_track():
    t = Tracker(new_track_confidence=0.5)
    weak = det(0.3, 0.3, score=0.4)
    t.update([weak], now=0)
    assert weak.track_id is None and not t.tracks
    strong = det(0.3, 0.3, score=0.8)
    t.update([strong], now=1)
    weak2 = det(0.31, 0.3, score=0.4)
    t.update([weak2], now=2)
    assert weak2.track_id == strong.track_id


def test_tamper_detects_covered_lens_after_sustain():
    td = TamperDetector(sustain_seconds=1.0, warmup_frames=2)
    rng = np.random.default_rng(0)
    scene = rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)
    for i in range(5):
        assert not td.update(scene, now=i * 0.1).tampered
    black = np.full_like(scene, 5)
    assert not td.update(black, now=1.0).tampered          # not yet sustained
    state = td.update(black, now=2.1)
    assert state.tampered and state.reason == "covered"
    assert not td.update(scene, now=2.2).tampered           # recovers


def test_tamper_detects_blur():
    td = TamperDetector(sustain_seconds=0.5, warmup_frames=3)
    rng = np.random.default_rng(1)
    scene = rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)
    for i in range(10):
        td.update(scene, now=i * 0.1)
    blurred = cv2.GaussianBlur(scene, (0, 0), 12)
    td.update(blurred, now=2.0)
    assert td.update(blurred, now=2.6).reason == "blurred"


def test_blur_ignored_while_driving():
    td = TamperDetector(sustain_seconds=0.1, warmup_frames=1)
    scene = np.random.default_rng(2).integers(0, 255, (240, 320, 3), dtype=np.uint8)
    for i in range(5):
        td.update(scene, now=i * 0.1)
    blurred = cv2.GaussianBlur(scene, (0, 0), 12)
    td.update(blurred, moving=True, now=1)
    assert not td.update(blurred, moving=True, now=2).tampered


def test_label_formats(tmp_path):
    p = tmp_path / "a.txt"
    p.write_text("person\nbicycle\nn/a\ncar\n")
    assert load_labels(p)[3] == "car"
    p.write_text("???\nperson\nbicycle\n")
    assert load_labels(p)[0] == "person"
    p.write_text("0  person\n2  car\n")
    assert load_labels(p) == {0: "person", 2: "car"}


@pytest.mark.skipif(not MODEL.is_file(), reason="run `guardian-drive download-model` first")
def test_real_model_finds_a_person():
    from guardian_drive.vision import TFLiteDetector

    d = TFLiteDetector(MODEL, LABELS, 0.4, 2, ["person"])
    # Draw a high-contrast human silhouette is unreliable for a CNN; use the
    # OpenCV pedestrian sample if available, else just check the call contract.
    video = Path("/tmp/models/vtest.avi")
    if video.is_file():
        cap = cv2.VideoCapture(str(video))
        for _ in range(100):
            cap.read()
        ok, frame = cap.read()
        dets = d.detect(frame)
        assert any(x.label == "person" for x in dets)
    else:
        assert d.detect(np.zeros((480, 640, 3), np.uint8)) == []
    assert d.last_ms > 0


def test_falling_person_keeps_identity():
    # Regression (found while building care mode): the box changes shape completely in a fall,
    # which used to create a new track and hide the upright->lying transition.
    t = Tracker()
    standing = det(0.4, 0.3, w=0.08, h=0.6)
    t.update([standing], now=0)
    t.update([det(0.4, 0.3, w=0.08, h=0.6)], now=0.1)
    lying = Detection("person", 0.9, (0.3, 0.75, 0.62, 0.9))
    t.update([lying], now=0.2)
    assert lying.track_id == standing.track_id
