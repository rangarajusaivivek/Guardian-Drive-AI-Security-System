# Results

> **These are simulation results, not measurements from a physical robot.**
> The AI numbers come from the real model running on real video on a desktop-class CPU.
> The drive and alert numbers come from a **hardware-in-the-loop (HIL) simulation**: the full Guardian
> stack runs in real time with the *same* Raspberry Pi GPIO driver code (gpiozero `Motor`,
> `DistanceSensor`), but on gpiozero's simulated pins and an emulated HC-SR04, with a synthetic camera scene.
> Raspberry Pi timings will differ - see [What changes on a real Pi](#what-changes-on-a-real-pi).
> Reproduce everything with `python benchmarks/run_results.py`.

**Test environment:** Intel(R) Xeon(R) Processor @ 2.30GHz, 2 cores, Python 3.13.18, 2026-12-03.
TFLite threads: 2. Test suite: **72 passed in 32.00s**.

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
real video above. **Not yet measured:** real falls by real people, which need a recorded, consented dataset
(e.g. public fall-detection datasets) - the most important validation still to do before relying on care mode.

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
