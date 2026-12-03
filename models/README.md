# Models

Run `guardian-drive download-model` to fetch:

| File | What | Source |
|---|---|---|
| `ssd_mobilenet_v2_coco_quant_postprocess.tflite` | SSD-MobileNet v2, COCO (90 classes), int8 quantised, 300x300 input, ~6 MB | [google-coral/test_data](https://github.com/google-coral/test_data) (Apache-2.0) |
| `coco_labels.txt` | Class names, one per line, index = class id | same |
| `movenet_single_pose_lightning_ptq.tflite` | v2: MoveNet Lightning pose, 17 keypoints, 192x192, ~3 MB (fall detection) | same |

Measured speed: ~11-13 ms per frame on a laptop CPU. Expect roughly 60-120 ms on a Pi 4 and less on a Pi 5 (estimates; run `guardian-drive selftest` to measure yours).

Any SSD-style TFLite detection model with the standard `TFLite_Detection_PostProcess`
outputs works. Point `detector.model_path` / `labels_path` at it. The output order is detected automatically.
