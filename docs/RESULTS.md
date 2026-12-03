# Results

> **These are simulation results, not measurements from a physical robot.**
> The AI numbers come from the real model running on real video on a desktop-class CPU.
> The drive and alert numbers come from a **hardware-in-the-loop (HIL) simulation**: the full Guardian
> stack runs in real time with the *same* Raspberry Pi GPIO driver code (gpiozero `Motor`,
> `DistanceSensor`), but on gpiozero's simulated pins and an emulated HC-SR04, with a synthetic camera scene.
> Raspberry Pi timings will differ - see [What changes on a real Pi](#what-changes-on-a-real-pi).
> Reproduce everything with `python benchmarks/run_results.py`.

**Test environment:** Intel(R) Xeon(R) Processor @ 2.30GHz, 2 cores, Python 3.13.18, 2026-12-03.
TFLite threads: 2. Test suite: **104 passed in 73.26s**.

## Summary

| Capability | Result |
|---|---|
| AI detection latency (SSD-MobileNet v2 int8, 300x300) | **17.1 ms** mean, 27.3 ms p95 |
| Full pipeline cost per frame (detect every 2nd frame + track + score + overlay + JPEG) | **23.1 ms** → ~43 fps of processing headroom (camera runs at 20 fps) |
| Tracker ID switches reduced by confidence hysteresis | **23.3%** fewer IDs (30 → 23) |
| Zone intrusion → alert | **202 ms** median, 207 ms p95 (10/10 detected) |
| Loitering (8 s threshold) → alert | 8.12 s median (5/5 detected) |
| Camera covered → tamper alert | 2.1 s median (2 s confirmation window by design; 8/8) |
| False alerts from 6 daytime walk-bys outside any zone | **0** |
| Connection lost → motors stopped (500 ms watchdog) | **504 ms** median, 517 ms max |
| Obstacle at 15 cm → forward motion blocked | 190 ms median; reversing away still allowed 10/10 |
| Emergency stop → pins at zero | 0.219 ms |
| Patrol: intruder alert → robot holds position | 5 ms after the alert |
| ML anomaly model (synthetic data) | recall **65.0%**, false-positive rate **2.8%** |
| **v2** Fall → `fall_detected` alert (care mode, disarmed) | **610 ms** after the collapse (5/5) |
| **v2** Person stays down → `person_down` alert (5 s setting) | 5.62 s after the collapse |
| **v2** MoveNet pose per person (standing people classified upright) | 4.9 ms (100.0%) |
| **v2** Encrypt + sign + store one alert snapshot | 2.8 ms |
| **v2** Verify evidence chain (500 entries, 100 files) | 0.09 s |
| **v2** Attack lab: same 7 attacks on both designs | original **6/7 compromised**, Guardian Drive **0/7** |
| **v3** Real falls (GMDCSA-24, 160 clips, unseen subjects) | sensitivity **78.5%**, specificity 85.2%, F1 0.81 (v2 rules: 32.9% sensitivity) |
| **v3** Glass break (ESC-50, 2000 clips) | AUC 0.976, recall 42.5% at 1.22% false alarms; smoke/CO pattern detector: 0 false alarms |
| **v3** Autonomous navigation (sim) | 5/5 missions, localisation error 1.5 cm mean (odometry drift up to 35 cm); self-docked: yes |
| **v4** PUF identity (emulated SRAM, 20 chips) | key failures -20..85 °C: **0%**, inter-chip distance 50.06%, clones recovered key 0/190 |
| **v4** Federated baseline, new home after 6 h | AUC **0.991** vs 0.735 local-only (synthetic homes); with DP ε=1: 0.976 |
| **v4** Detector robustness | recall under heavy motion blur 10.0%, very low light 0.3%; black-box patch attack 20.0% success |

## 1. AI on real video

Input: OpenCV's public pedestrian sample (`vtest.avi`, 768x576, resized to 640x480), first 300 frames, on average
5.69 people per frame at confidence >= 0.5.

| Metric | mean | median | p95 | max |
|---|---|---|---|---|
| Detector latency (ms, incl. resize + colour conversion) | 17.1 | 15.9 | 27.3 | 33.2 |
| Full pipeline per frame (ms) | 23.1 | 19.6 | 49.1 | 55.0 |

**Tracker stability.** The same detector, the same frames: a plain IoU tracker created
30 track IDs; with confidence hysteresis (weak detections may continue a
track but never start one) it created 23 - **23.3% fewer identity switches**,
which keeps dwell-time and loitering measurements from resetting when a person's confidence dips.

## 2. Hardware-in-the-loop scenarios

![Motor outputs read back from simulated GPIO pins](images/pin_trace.png)

*The dashboard sends drive commands at 10 Hz. When they stop ("connection lost"), the watchdog
de-energises both H-bridge channels 523 ms later. Raw samples:
`benchmarks/results/pin_trace.csv`.*

| Scenario | n | median | p95 / max | Notes |
|---|---|---|---|---|
| Intruder appears inside a restricted zone → `zone_intrusion` alert | 10 | 202 ms | 207 ms | includes 2-hit track confirmation |
| Person stands still → `loitering` alert (threshold 8 s) | 5 | 8.12 s | 8.12 s | ≈ threshold + confirmation |
| Lens covered → `camera_tamper` alert | 8 | 2.1 s | 2.11 s | 2 s sustain avoids alerts on brief shadows |
| Lens uncovered → tamper state clears | 8 | 0.1 s | 0.11 s | |
| Drive commands stop → both wheels at 0 (watchdog 500 ms) | 20 | 504 ms | 517 ms | 20 ms watchdog tick |
| Obstacle placed at 15 cm while driving forward → forward blocked | 10 | 190 ms | 282 ms | emulated HC-SR04, median-of-5 filter |
| E-stop pressed → pins at zero | 20 | 0.219 ms | 0.401 ms | synchronous |
| Patrolling, intruder enters zone → alert | 5 | 182 ms | 190 ms | |
| ... → robot stops to watch | 5 | 5 ms | 29 ms | after the alert |
| 6 people walk past (daytime, no zones) | - | **0 alerts** | - | 7 tracks created; person alone scores 30 < 60 threshold |

In these scenarios the detection stage is the simulator's ground truth (the synthetic people are not
photographic), so the timings measure tracking, rules, alerting and motor control. Detector cost is
measured separately in section 1; add one detector call (~17 ms here) for the full picture.

### Bugs the HIL simulation caught

These passed the plain simulator and the unit tests, and only surfaced once the real gpiozero driver code
ran against simulated pins:

1. **Watchdog latency doubled by a blocking sensor read.** The distance sensor was polled inside the watchdog
   loop; gpiozero's `DistanceSensor` read blocks while it fills its sample queue. Stop latency with a 300 ms watchdog
   measured **~666 ms**. Fix: separate sensor thread, 20 ms watchdog tick → now within 17 ms of the setting.
2. **"No echo yet" read as an obstacle touching the bumper.** At start-up the sensor reports 0 cm, which blocked
   forward driving. Fix: readings below the HC-SR04's 2 cm minimum are treated as "no reading".
3. **Documentation error.** gpiozero 2.x puts PWM on the direction pins and holds ENA/ENB high, not the other way round.
   Wiring docs corrected.

## 3. ML anomaly model

Synthetic activity data (not real recordings): 14 days of one-minute windows sampled hourly (336 windows) with
busy days (0-3 people, moderate motion) and still nights. Test set: 3 new normal days (72 windows) plus
20 windows each of three anomaly types.

| Anomaly type | Recall |
|---|---|
| Activity at night (00:00-05:00, 23:00) | 75.0% |
| Crowd by day (6-10 people) | 100.0% |
| One person lingering 6-10 min by day | 20.0% |
| **Overall** | **65.0%** |
| False-positive rate on normal windows | 2.8% |
| Precision | 95.1% |

The model reliably catches crowds and most night-time activity, but **misses most long-dwell cases (only 20.0% caught)**.
One person standing still by day looks statistically close to normal daytime activity. That is why Guardian Drive pairs
the ML model with explicit rules: the `loitering` rule catches every one of those cases (section 2). The ML model is a
backstop for patterns nobody wrote a rule for, not a replacement for rules.

Real-world accuracy depends on how varied a camera's "normal" is and must be measured after deployment (the model
learns on-device).

## 4. v2: care mode, evidence integrity and the attack lab

### Fall and person-down detection

MoveNet Lightning ran on 200 person crops from the pedestrian video: 4.9 ms mean per person; the shoulders and hips were confident in 94.0% of crops, and 100.0% of those (all of them standing or walking) were classified upright (median torso angle 2.7° from vertical; 'lying' starts at 55°). When the pose is not confident, the box-shape fallback decides.

| Scenario (HIL, security **disarmed**) | n | median | max |
|---|---|---|---|
| Person collapses → `fall_detected` alert | 5 | 610 ms | 611 ms |
| Person stays down → `person_down` alert (setting: 5 s) | 5 | 5.62 s | 5.62 s |

The synthetic people are drawings, so the HIL scenarios use the box-shape signal; the pose model is measured on
real video above. Real falls by real people are evaluated on the public GMDCSA-24 dataset in
[section 5](#5-v3-real-falls-sound-events-and-autonomy).

### Evidence integrity

| Metric | Result |
|---|---|
| Encrypt (AES-256-GCM) + hash + sign (Ed25519) + store one 640x480 snapshot | 2.8 ms median |
| Verify 500 chained entries and decrypt + hash 100 files | 0.09 s (5801 entries/s) |

Tamper tests (all in `tests/test_v2.py`): editing an entry, deleting one, swapping a snapshot file and
re-computing a hash without the signing key are each detected and pinpointed to the first bad entry; an
exported bundle verifies with the standalone script on another machine.

### Attack lab

| Attack | Original design (2017) | Guardian Drive |
|---|---|---|
| **Unauthenticated control**<br><sub>attacker on the same Wi-Fi sends a drive command</sub> | **Compromised:** Robot drove forward - no credentials needed | **Blocked:** HTTP 401/401, WebSocket closed (4401); motors untouched |
| **Cross-site request forgery**<br><sub>a web page the owner visits sends commands</sub> | **Compromised:** Drive-by <img> tag drove the robot | **Blocked:** disarm without CSRF token: HTTP 403; cross-origin WebSocket closed |
| **Sniff and replay**<br><sub>capture traffic on the network and send it again</sub> | **Compromised:** Command readable in plaintext; replay drove the robot | **Blocked:** plaintext HTTP refused (TLS only); replayed session after logout: HTTP 401 |
| **Connection exhaustion (DoS)**<br><sub>5 idle connections, then the owner sends STOP</sub> | **Compromised:** All 5 link slots taken - owner's STOP never arrived | **Blocked:** owner still served (HTTP 200) |
| **Runaway on link loss**<br><sub>Wi-Fi drops (or is jammed) while driving</sub> | **Compromised:** Still driving 1.5 s later - nothing stops it | **Blocked:** stopped the instant the link closed (500 ms watchdog as backup) |
| **Malicious motor values**<br><sub>send huge or NaN wheel speeds</sub> | Only fixed full-speed commands exist (no speed control at all) | **Blocked:** 1e9 capped to 0.80; NaN -> stop (0, 0) |
| **Password brute force**<br><sub>guess passwords until one works</sub> | **Compromised:** Nothing to guess - there is no password | **Blocked:** locked out after 5 failures (HTTP 429); even the right password refused (HTTP 429) |

**Score:** original design compromised by 6/7 attacks; Guardian Drive by 0/7.

Reproduce with `guardian-drive range` (everything runs on 127.0.0.1).

## 5. v3: real falls, sound events and autonomy

### Fall detection on real people (GMDCSA-24)

Dataset: **GMDCSA-24** (Alam, Sufian, Dutta, Leo and Hameed, *Data in Brief* 57, 2024,
[doi:10.1016/j.dib.2024.110892](https://doi.org/10.1016/j.dib.2024.110892)): 160 short clips of
4 actors in 3 real homes, recorded on a 720p laptop webcam. Using the release's folder labels: 79 falls
and 81 activities of daily living, including the hard ones (lying down to sleep, push-ups, picking
things up). The paper's abstract counts 81 / 79; the clip-level labels used here come from the repository.
No frames are redistributed; only aggregate numbers are published.

The full on-robot pipeline was replayed on every clip (SSD-MobileNet person detection, tracking, MoveNet pose,
the fall logic): 12,891 frames, a person was detected in 76.0% and the
pose was confident in 91.2% of those.

| Detector | Evaluated on | Sensitivity | Specificity | Precision | F1 |
|---|---|---|---|---|---|
| v2 rules, default settings | all 160 clips | 32.9% | 97.5% | 92.9% | 0.486 |
| v2 rules, tuned on subjects 1-2 | subjects 3-4 (unseen) | 36.8% | 88.1% | 73.7% | 0.491 |
| **v3 learned model** (gradient boosting on 2 s windows) | unseen subjects, both folds pooled | **78.5%** | **85.2%** | 83.8% | **0.81** |

The rule-based v2 detector was too conservative on real video: it missed two out of three falls (slow,
partial or sideways falls rarely produce the sharp box/pose change the rules wait for). v3 replaces it with a
small gradient-boosted model over 12 motion and shape features of the person's track in a 2 s window
(most important: `top_drop` 0.48, `aspect_end` 0.18, `aspect_max_rise` 0.09), exported as plain JSON (50 KB, no pickle) and evaluated
**leave-subjects-out**: train on two actors, test on the other two, then swap (folds: 65.8% sens., 88.1% spec. / 90.2% sens., 82.1% spec.).
Median alert latency 0.81 s after the fall starts. Threshold 0.86.

Most remaining false alarms were people deliberately lying down on a bed or sofa, which is why v3 adds
**rest zones**: draw the bed/sofa and "person down" is not raised there (a fall *onto* the floor next to it still is).
The live tracker also re-identifies a person whose track splits mid-fall and escalates if someone fell and then
vanished from view (e.g. behind furniture), instead of silently dropping them.

Caveats: 4 actors, staged falls, one camera type. Elderly real-world falls are slower and often partial; collect
consented data in the target home before relying on it. Care mode is an assistive alert, not a medical device.

### Sound events (ESC-50)

Dataset: **ESC-50** (K. J. Piczak, *ESC: Dataset for Environmental Sound Classification*, ACM Multimedia 2015):
2,000 five-second clips in 50 classes, official 5 folds. The robot listens for:

| Event | Method | Result on ESC-50 |
|---|---|---|
| Smoke alarm (T3) / CO alarm (T4) | tone tracking (3-4 kHz) + the standard temporal beep pattern | **0 false alarms in 2000 clips** (incl. clock alarms, sirens, birds); detects synthetic T3/T4 patterns in tests |
| Glass breaking | log-mel features + gradient boosting, threshold chosen inside each training fold | AUC **0.976**, recall 42.5%, precision 41.5%, false alarms 1.22% of other clips |
| Loud noise | level jump above the adaptive background | - |

Glass break is genuinely hard with 40 positive clips: most false alarms are can opening (12), hand saw (4), pig (3). A
3-window variant raised precision (60.0%) but lost recall (30.0%), so the
1-window model ships. Treat glass break as a hint that sends the robot to look, not as a confirmed break-in.
ESC-50 contains no smoke/CO alarms, so the alarm detector's *sensitivity* is only tested on synthetic patterns.

### Autonomous navigation (simulation)

The real `Navigator` (occupancy grid, A* on an inflated map, pure pursuit, lidar scan-matching (ICP) against the
map, AprilTag visual docking) drove a simulated robot through an 8 x 6 m flat in real time, with noisy wheel
odometry and a simulated 180-beam lidar. Reproduce with `python benchmarks/navigation_sim.py`.

| Mission | Result | Time | Localisation error (mean) | (max) | Raw odometry error at end |
|---|---|---|---|---|---|
| goto bedroom | arrived at bedroom | 36.8 s | 1.5 cm | 3.6 cm | 6 cm |
| goto kitchen | arrived at kitchen | 17.5 s | 0.9 cm | 2.4 cm | 10 cm |
| goto front door | arrived at front_door | 27.5 s | 1.3 cm | 3.4 cm | 27 cm |
| goto hallway | arrived at hallway | 22.0 s | 1.0 cm | 2.4 cm | 4 cm |
| dock | docked | 28.5 s | 1.0 cm | 2.2 cm | 35 cm |
| undock goto living room | arrived at living_room | 11.3 s | 1.5 cm | 2.9 cm | 18 cm |
| goto bedroom obstacle | arrived at bedroom | 31.3 s | 1.2 cm | 2.8 cm | 29 cm |

Scan matching keeps the position estimate within a few centimetres while wheel odometry alone drifts by tens of
centimetres; 874 corrections were accepted and 0
rejected by the gating rule. In the last mission a box was dropped in front of the robot mid-route: the live lidar
marked it, the planner routed round it, and the physics recorded zero collisions. Battery-driven auto-docking and
resuming an interrupted patrol are covered by the tests.

A real robot adds wheel slip, lidar reflections from glass and mirrors, and doors that move; build the map
on the robot itself and keep the cliff sensors and watchdog as the safety layer underneath.

## 6. v4: hardware identity, federated learning and robustness

### PUF device identity

An emulated SRAM PUF (20 chips x 8192 cells, mismatch + temperature-dependent noise + ageing
drift) feeds a fuzzy extractor (dark-bit masking + code-offset with a 7x repetition code) that
re-derives a 256-bit key at every boot; only public helper data is stored. The key seeds the robot's
Ed25519 identity for challenge-response attestation (`/api/attest`, `guardian-drive puf verify`).
Reproduce with `python benchmarks/puf_eval.py`.

| Metric | Result | Ideal |
|---|---|---|
| Intra-chip distance (reliability) | -20 °C 6.95%, 0 °C 6.19%, 25 °C 5.34%, 60 °C 6.54%, 85 °C 7.45% | low (SRAM PUFs: ~3-10%) |
| Inter-chip distance (uniqueness) | 50.06% (min 48.32%, max 51.66%) | 50% |
| Bit aliasing | 50.03% ± 11.04% | 50% |
| Key reconstruction failures, -20 to 85 °C | 0% | 0 |
| ... after 5 years of simulated ageing | 6/1000 | 0 |
| Another chip given the stolen helper data | 0/190 keys recovered | 0 |

This is an emulation: a Raspberry Pi does not expose its SRAM power-up state, so on hardware the bits come from
an external SRAM or a microcontroller that dumps its uninitialised RAM (`SramDumpPuf`). The ageing result shows
why real deployments re-enrol or use a stronger code (BCH) for long lifetimes.

### Federated anomaly learning

Each home keeps per-time-of-day sufficient statistics (count, sum, sum of outer products) of clipped activity
features. Homes add Gaussian noise (differential privacy) and pairwise masks that cancel only in the sum (secure
aggregation; max relative error after unmasking 3e-13); the server learns
only the total. A new home starts from that federated prior and shrinks towards its own data.

Evaluated on 8 new homes (150 injected intrusions and
loitering windows each, 7 test days) after a federation of 30 homes. Cells are
**AUC / detection rate at 1% false positives**. Reproduce with `python benchmarks/federated_sim.py`.

| Model | 6 h of local data | 1 day | 3 days | 7 days |
|---|---|---|---|---|
| Local Isolation Forest (v1/v2 model) | 0.735 / 0.017 | 0.982 / 0.712 | 0.982 / 0.766 | 0.985 / 0.772 |
| Local Gaussian baseline | 0.612 / 0.34 | 0.833 / 0.766 | 0.833 / 0.764 | 0.996 / 0.94 |
| **Federated prior + local** | 0.991 / 0.867 | 0.993 / 0.901 | 0.994 / 0.907 | 0.996 / 0.942 |
| Federated + local, DP ε = 1 | 0.976 / 0.727 | 0.981 / 0.759 | 0.983 / 0.771 | 0.994 / 0.918 |
| Federated + local, DP ε = 0.5 | 0.916 / 0.366 | 0.94 / 0.423 | 0.951 / 0.473 | 0.99 / 0.875 |

The federated prior removes the cold start: useful detection from the first hours instead of after days. DP costs
accuracy early (ε = 0.5 is expensive) and matters less as local data grows. The local Gaussian dips on days 1-3
because it has not yet seen a weekend. **The homes are synthetic** (4 household routines with jitter); real
households are messier, so treat the size of the gap as indicative.

### Detector robustness and an adversarial patch

60 frames of the pedestrian video, 329 people. Labels are the
detector's own confident boxes on the clean frame, so this measures **degradation relative to clean**.
Reproduce with `python benchmarks/robustness.py`.

| Corruption | Mild | Medium | Severe |
|---|---|---|---|
| noise | 97.3% | 86.6% | 61.1% |
| motion blur | 87.5% | 43.5% | 10.0% |
| low light | 95.7% (92.1% with CLAHE) | 80.5% (66.6% with CLAHE) | 0.3% (0.9% with CLAHE) |
| jpeg | 95.7% | 93.3% | 85.4% |
| fog | 91.8% (89.7% with CLAHE) | 86.0% (85.7% with CLAHE) | 67.2% (84.5% with CLAHE) |
| night cheap cam | 83.6% (77.2% with CLAHE) | 19.8% (28.3% with CLAHE) | 0.0% (0.3% with CLAHE) |

- **Darkness and motion blur are the real enemies.** Below about 10% of normal light, or with a 25-pixel blur,
  the detector sees almost nobody. Software contrast enhancement (CLAHE) recovers fog but not darkness, so the
  answer is hardware: a NoIR camera with IR illuminators, a faster shutter, and the tamper detector flagging a
  dark or blurred view (already in place).
- **Black-box adversarial patch:** a random-search attack using only the detector's output scores hid
  20.0% of people within 300 queries (median 57
  queries when it worked) with a patch of ~29 px on the torso; a random patch of the
  same size hid 0.0%. This is a digital attack with unlimited query access, an
  upper bound on a real attacker, but it is a reason not to rely on the person detector alone: sound events,
  the activity-anomaly model (fed by raw scene motion) and a second viewpoint (v4 camera link) do not depend on it.

## What changes on a real Pi

- **AI speed:** expect several times slower than this desktop CPU on a Pi 4, and faster on a Pi 5. Run
  `guardian-drive selftest` on the Pi for the real number and raise `detector.every_n_frames` if needed.
  Alert latency grows by roughly one detector call.
- **Watchdog / e-stop:** the logic is identical; gpiozero on a Pi drives the pins through lgpio, so expect a
  few extra milliseconds per pin write.
- **Ultrasonic:** real echoes are noisier than the emulation (soft surfaces, angles); the median filter helps,
  but test the obstacle stop with the wheels off the ground first.
- **Camera:** real lighting, motion blur and lens quality affect both detection and tamper thresholds.

Replace this page with measurements from the robot once it is built: the same script runs on the Pi.
