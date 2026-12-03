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

`download-model --edgetpu` also fetches `ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite` for a Coral USB Accelerator (`detector.accelerator = "edgetpu"`).

## Models trained by this project (in the repository)

Both are gradient-boosted trees exported as plain JSON (no pickle, nothing executable) and evaluated by `vision/fall_model.FallClassifier`.

| File | What | Trained on | Reproduce |
|---|---|---|---|
| `fall_gbm.json` (~50 KB) | v3 fall classifier over 12 track features in a 2 s window | GMDCSA-24 (Alam et al., Data in Brief 2024; MIT licence) | `benchmarks/fall_dataset_eval.py`, then `benchmarks/train_fall_model.py` |
| `glass_gbm.json` | v3 glass-break classifier over log-mel statistics of 1 s of audio | ESC-50 (Piczak 2015; **CC BY-NC 3.0**) | `benchmarks/train_glass_model.py` |

`glass_gbm.json` is derived from ESC-50, whose licence is non-commercial. Treat that file as CC BY-NC 3.0 and retrain it on commercially licensed audio before any commercial use. The rest of the project is MIT.
