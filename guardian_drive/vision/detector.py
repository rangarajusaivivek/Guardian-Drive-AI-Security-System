"""Object detectors.

TFLiteDetector  - SSD-MobileNet v2 (COCO, int8 quantised) through LiteRT
                  (`ai-edge-litert`, the new name of tflite-runtime). Runs at
                  roughly 8-15 fps on a Pi 4 / 20+ on a Pi 5, ~10 ms on a laptop.
MotionDetector  - background-subtraction fallback when no model is installed.
                  Reports generic "motion" blobs.
SimDetector     - reads ground truth from the synthetic camera, for demos/tests.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)


@dataclass
class Detection:
    label: str
    score: float
    box: tuple[float, float, float, float]   # x1, y1, x2, y2 normalised 0..1
    track_id: int | None = None
    extra: dict = field(default_factory=dict)

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.box
        return (x1 + x2) / 2, (y1 + y2) / 2

    @property
    def foot(self) -> tuple[float, float]:
        """Bottom-centre: where a person stands. Best point for zone tests."""
        x1, _, x2, y2 = self.box
        return (x1 + x2) / 2, y2

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.box
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def load_labels(path: Path) -> dict[int, str]:
    """Supports plain one-per-line files ("n/a" gaps), "id label" files, and '???' headers."""
    lines = [l.rstrip("\n") for l in path.read_text(encoding="utf-8").splitlines()]
    labels: dict[int, str] = {}
    offset = 1 if lines and lines[0].strip() == "???" else 0
    for i, line in enumerate(lines):
        line = line.strip()
        if not line:
            continue
        parts = line.split(maxsplit=1)
        if len(parts) == 2 and parts[0].isdigit():
            labels[int(parts[0])] = parts[1].strip()
        else:
            labels[i - offset] = line
    return labels


def _load_interpreter(model_path: str, threads: int, accelerator: str = "cpu"):
    """LiteRT interpreter on the CPU (XNNPACK) or a Coral Edge TPU (needs libedgetpu and an *_edgetpu model)."""
    errors = []
    for mod in ("ai_edge_litert.interpreter", "tflite_runtime.interpreter", "tensorflow.lite"):
        try:
            module = __import__(mod, fromlist=["Interpreter"])
            if accelerator == "edgetpu":
                import platform
                lib = {"Linux": "libedgetpu.so.1", "Darwin": "libedgetpu.1.dylib", "Windows": "edgetpu.dll"}[
                    platform.system()]
                delegate = module.load_delegate(lib)
                return module.Interpreter(model_path=model_path, experimental_delegates=[delegate])
            return module.Interpreter(model_path=model_path, num_threads=threads)
        except ImportError as exc:
            errors.append(f"{mod}: {exc}")
    raise ImportError("No TFLite runtime found. Install it with: pip install ai-edge-litert\n" + "\n".join(errors))


class TFLiteDetector:
    name = "tflite"

    def __init__(self, model_path: Path, labels_path: Path, min_confidence: float = 0.5,
                 threads: int = 4, watch_labels: list[str] | None = None, accelerator: str = "cpu") -> None:
        self.interpreter = _load_interpreter(str(model_path), threads, accelerator)
        self.accelerator = accelerator
        self.interpreter.allocate_tensors()
        inp = self.interpreter.get_input_details()[0]
        self._input_index = inp["index"]
        self._input_dtype = inp["dtype"]
        _, self.in_h, self.in_w, _ = inp["shape"]
        self._float_mean_std = (127.5, 127.5)
        self.labels = load_labels(labels_path)
        self.min_confidence = min_confidence
        # Keep-alive threshold: weaker detections may *continue* an existing track
        # but never start a new one (the tracker enforces that). Cuts ID churn.
        self.keep_confidence = max(0.2, min_confidence - 0.15)
        self.watch = set(watch_labels or [])
        self._map_outputs()
        self.last_ms = 0.0
        log.info("TFLite detector loaded: %s (%dx%d, %s)", model_path.name, self.in_w, self.in_h,
                 np.dtype(self._input_dtype).name)

    def _map_outputs(self) -> None:
        """Find boxes / classes / scores / count outputs.

        Output order differs between model exports (TF1 SSD: boxes, classes,
        scores, count; some TF2 exports: scores, boxes, count, classes), so we
        identify them by shape first and fall back to tensor-name order.
        """
        outs = self.interpreter.get_output_details()
        boxes = [o for o in outs if len(o["shape"]) == 3 and o["shape"][-1] == 4]
        count = [o for o in outs if int(np.prod(o["shape"])) == 1]
        vectors = [o for o in outs if len(o["shape"]) == 2]
        if len(boxes) != 1 or len(count) != 1 or len(vectors) != 2:
            raise ValueError("Unsupported detection model: expected SSD-style post-processed outputs")
        self._boxes_i, self._count_i = boxes[0]["index"], count[0]["index"]
        vectors.sort(key=lambda o: o["name"])
        # Name order for TFLite_Detection_PostProcess is :1 = classes, :2 = scores
        self._classes_i, self._scores_i = vectors[0]["index"], vectors[1]["index"]
        self._verified = False

    def _verify_order(self, classes: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # Scores are probabilities; classes are whole numbers. Swap once if the export disagrees.
        if not self._verified and (scores.max(initial=0) > 1.0 or
                                   (np.all(np.mod(scores, 1) == 0) and not np.all(np.mod(classes, 1) == 0))):
            self._classes_i, self._scores_i = self._scores_i, self._classes_i
            classes, scores = scores, classes
            log.info("Detector output order auto-corrected (scores/classes swapped)")
        if scores.max(initial=0) > 0:
            self._verified = True
        return classes, scores

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        t0 = time.perf_counter()
        rgb = cv2.cvtColor(cv2.resize(frame_bgr, (self.in_w, self.in_h)), cv2.COLOR_BGR2RGB)
        if self._input_dtype == np.float32:
            mean, std = self._float_mean_std
            tensor = ((rgb.astype(np.float32) - mean) / std)[None]
        else:
            tensor = rgb.astype(self._input_dtype)[None]
        self.interpreter.set_tensor(self._input_index, tensor)
        self.interpreter.invoke()
        boxes = self.interpreter.get_tensor(self._boxes_i)[0]
        classes = self.interpreter.get_tensor(self._classes_i)[0]
        scores = self.interpreter.get_tensor(self._scores_i)[0]
        count = int(self.interpreter.get_tensor(self._count_i).flatten()[0])
        classes, scores = self._verify_order(classes, scores)
        dets: list[Detection] = []
        for i in range(min(count, len(scores))):
            score = float(scores[i])
            if score < self.keep_confidence:
                continue
            label = self.labels.get(int(classes[i]), str(int(classes[i])))
            if self.watch and label not in self.watch:
                continue
            ymin, xmin, ymax, xmax = (float(np.clip(v, 0, 1)) for v in boxes[i])
            if xmax <= xmin or ymax <= ymin:
                continue
            dets.append(Detection(label, score, (xmin, ymin, xmax, ymax)))
        self.last_ms = (time.perf_counter() - t0) * 1000
        return dets


class MotionDetector:
    """Background subtraction. Also provides the motion fraction used by the anomaly model."""

    name = "motion"

    def __init__(self, min_area: float = 0.004, scale_width: int = 320) -> None:
        self.bg = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=32, detectShadows=False)
        self.min_area = min_area
        self.scale_width = scale_width
        self.motion_fraction = 0.0
        self.last_ms = 0.0
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def reset(self) -> None:
        self.bg = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=32, detectShadows=False)

    def update(self, frame_bgr: np.ndarray) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        sw = self.scale_width
        small = cv2.resize(frame_bgr, (sw, int(h * sw / w)))
        mask = self.bg.apply(cv2.GaussianBlur(small, (5, 5), 0))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)
        mask = cv2.dilate(mask, self._kernel, iterations=2)
        self.motion_fraction = float(np.count_nonzero(mask)) / mask.size
        return mask

    def detect(self, frame_bgr: np.ndarray, mask: np.ndarray | None = None) -> list[Detection]:
        t0 = time.perf_counter()
        if mask is None:
            mask = self.update(frame_bgr)
        mh, mw = mask.shape[:2]
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dets = []
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            if (w * h) / (mw * mh) < self.min_area:
                continue
            score = min(0.99, 0.4 + cv2.contourArea(c) / (mw * mh) * 10)
            dets.append(Detection("motion", score, (x / mw, y / mh, (x + w) / mw, (y + h) / mh)))
        self.last_ms = (time.perf_counter() - t0) * 1000
        return dets


class SimDetector:
    """Uses the synthetic camera's ground truth instead of a neural network."""

    name = "simulated"

    def __init__(self, camera, watch_labels: list[str] | None = None) -> None:
        self.camera = camera
        self.watch = set(watch_labels or [])
        self.last_ms = 0.0

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        dets = []
        for label, score, box in self.camera.ground_truth():
            if not self.watch or label in self.watch:
                dets.append(Detection(label, score, box))
        return dets


def build_detector(cfg, camera):
    """Choose the best detector available: real model > simulated ground truth > motion."""
    d = cfg.detector
    backend = d.backend.lower()
    model, labels = cfg.path(d.model_path), cfg.path(d.labels_path)
    if backend in ("auto", "tflite"):
        if model.is_file() and labels.is_file():
            try:
                acc = getattr(d, "accelerator", "cpu")
                if acc == "edgetpu":
                    tpu = model.with_name(model.stem + "_edgetpu.tflite")
                    if tpu.is_file():
                        try:
                            return TFLiteDetector(tpu, labels, d.min_confidence, d.threads, d.watch_labels, "edgetpu")
                        except Exception as exc:
                            log.warning("Coral Edge TPU unavailable (%s) - using the CPU", exc)
                    else:
                        log.warning("No Edge TPU model at %s - run download-model --edgetpu", tpu)
                return TFLiteDetector(model, labels, d.min_confidence, d.threads, d.watch_labels)
            except Exception as exc:
                if backend == "tflite":
                    raise
                log.warning("TFLite detector unavailable: %s", exc)
        elif backend == "tflite":
            raise FileNotFoundError(f"Model not found at {model}. Run: guardian-drive download-model")
        else:
            log.warning("No model at %s - run `guardian-drive download-model` for AI detection", model)
    if backend in ("auto", "simulated") and getattr(camera, "name", "") == "synthetic":
        return SimDetector(camera, d.watch_labels)
    return MotionDetector()
