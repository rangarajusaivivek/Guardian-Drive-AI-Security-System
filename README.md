# Guardian Drive: AI Security System (Raspberry Pi)

[![CI](https://github.com/rangarajusaivivek/Guardian-Drive-AI-Security-System/actions/workflows/ci.yml/badge.svg)](https://github.com/rangarajusaivivek/Guardian-Drive-AI-Security-System/actions/workflows/ci.yml)
![Version](https://img.shields.io/badge/version-4.0-blue) ![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue) ![License](https://img.shields.io/badge/license-MIT-green)

A mobile security robot that watches, thinks and alerts. A Raspberry Pi drives a camera car, runs a neural network on the live video, tracks people over time, scores threats in real time, learns what "normal" looks like with machine learning, and pushes alerts with snapshots to your phone. You control and monitor it from a hardened, password-protected web dashboard.

![Dashboard: real-time detection, zone intrusion alert, threat level and drive controls](docs/images/dashboard.jpg)
<sub>Dashboard running the real SSD-MobileNet model on the OpenCV pedestrian sample video. A person crossing the red "Entrance" zone triggers a critical alert with a snapshot.</sub>

---

## What it does

| | |
|---|---|
| **Real-time AI detection** | SSD-MobileNet v2 (COCO, int8) on LiteRT/TFLite detects people, vehicles, bags and possible weapons. Measured at about 13 ms per frame on a laptop CPU. |
| **Multi-object tracking** | Stable IDs across frames, with confidence hysteresis to reduce ID switching. Gives dwell time, speed and path for each person. |
| **Threat engine** | Scores zone intrusion, loitering, possible weapons, vehicles and after-hours activity from 0 to 100. The threat level decays over time. Per-zone and per-person cooldowns stop alert spam. |
| **ML anomaly detection** | An Isolation Forest learns this camera's normal activity by time of day and flags unusual patterns. For example, motion at 3 a.m. in a room that is always still. It retrains itself and never learns from anomalous windows. |
| **Camera tamper detection** | Detects a covered, blinded (flashlight) or blurred lens from brightness, contrast and sharpness baselines. Tamper alerts fire even when the system is disarmed. |
| **Restricted zones** | Draw polygons on the live video. A zone trips on the person's feet, not their box, so walking past a doorway doesn't trigger it. |
| **Alerts** | Phone push through [ntfy](https://ntfy.sh) with the snapshot attached, or any JSON webhook (Discord, Slack, Home Assistant), optionally HMAC-signed. |
| **Secure remote driving** | WebSocket control with a dead-man watchdog, obstacle stop (HC-SR04), server-side speed cap, latched e-stop and a single-driver lock. Patrol mode pauses itself to watch an intruder. |
| **Hardened web app** | TLS, scrypt passwords, HttpOnly + SameSite=Strict sessions, CSRF tokens, WebSocket origin checks, login lockout, strict CSP, audit log, sandboxed systemd service. |
| **Runs without hardware** | Simulator mode has a synthetic room, walking intruders, camera covering and obstacles. HIL mode runs the real Pi GPIO code on simulated pins. |

## New in v2: care, privacy and provable evidence

![Care mode: a simulated fall triggers "possible fall" and then "person down" alerts, each with a video clip](docs/images/care-mode.jpg)

| | |
|---|---|
| **Care mode: fall and person-down detection** | MoveNet pose estimation (17 keypoints) plus a box-shape fallback tells upright from lying. A sudden collapse raises **"possible fall"**; staying down for `down_seconds` raises **"person down, may need help"**. Both fire **even when security is disarmed**, so the robot can watch over someone living alone. This is an assistive alert, not a medical device. |
| **Privacy by design** | Optionally blur people in the live view (or everywhere). Draw **privacy masks** over areas such as a neighbour's window: masked pixels are never analysed, streamed or stored. |
| **Signed, tamper-evident evidence** | Every alert, clip, audit action and retention purge goes into a **hash chain signed with the robot's Ed25519 key**. Editing, deleting, reordering or swapping anything is detected and pinpointed. One-click **export** bundles the evidence with a standalone verifier for police or insurers. |
| **Encrypted at rest** | Snapshots and clips are AES-256-GCM encrypted; the key can live outside the SD card (`GUARDIAN_STORAGE_KEY`). |
| **Alert video clips** | 5 s before and 5 s after every alert, playable in the dashboard and convertible to MP4. |
| **Two-factor login** | TOTP (Google Authenticator, Authy, 1Password ...) with replay protection: `guardian-drive setup-2fa`. |
| **Attack lab** | `guardian-drive range` emulates the original 2017 firmware and runs the same 7 attacks against it and against Guardian Drive, all on localhost. Result: **original 6/7 compromised, Guardian Drive 0/7.** See [docs/RANGE.md](docs/RANGE.md). |
| **Automation** | GitHub Actions runs the tests on Linux and Windows, the attack lab, bandit static analysis, a dependency audit, benchmarks and a Docker build with a smoke test. `docker compose up` gives a full demo. |

## New in v3: autonomy, real-world fall data and sound

<img src="docs/images/map-panel.png" alt="Robot and map panel: occupancy map, robot pose, planned path to the bedroom, battery and mission buttons" width="320" align="right">

| | |
|---|---|
| **Fall detection trained on real falls** | The v2 rules caught only 1 in 3 real falls on the public **GMDCSA-24** dataset. v3 ships a small learned model (gradient boosting, 50 KB JSON) that catches **78.5% of falls at 85.2% specificity on people it never saw in training**. Rest zones (bed, sofa) stop "person down" alerts where lying down is normal. |
| **Maps and drives itself** | Lidar occupancy map, A* path planning, lidar scan-matching localisation (about 1 cm error in simulation while wheel odometry drifts by tens of cm), and live obstacle avoidance. Send it to a room, patrol rooms, or cancel from the dashboard map. |
| **Self-docking and charging** | Finds its dock by an AprilTag, docks visually, goes to charge on its own when the battery is low, and resumes the patrol afterwards. |
| **Safety sensors** | Cliff sensors stop it at stairs (fail-safe), and an IMU detects being picked up (theft) or tipped over. Both alert even when disarmed. |
| **Hears the house** | Recognises the standard **smoke (T3) and CO (T4) alarm patterns** (0 false alarms on 2,000 ESC-50 clips), glass breaking, and sudden loud noises. |
| **Alerts when the Wi-Fi is down** | Falls back to SMS over a cellular modem and to authenticated LoRa radio, with an outbox that delivers queued alerts when the connection returns. |
| **AI accelerator** | Optional Coral Edge TPU, with automatic CPU fallback. |

<br clear="right">

## New in v4: fleet, identity and research

| | |
|---|---|
| **Fixed cameras dispatch the robot** | Any camera (another Guardian Drive, Frigate, Home Assistant, an ESP32 with a PIR sensor) sends an HMAC-signed alert; the robot drives there and reports **confirmed intruder** or **nothing found**. |
| **Hardware-rooted identity (PUF)** | An SRAM PUF and fuzzy extractor re-derive the robot's key at every boot, so it is never stored. The robot proves who it is and which firmware it runs with signed challenge-response attestation. |
| **Federated anomaly learning** | Homes share only noisy, masked statistics (differential privacy and secure aggregation). A new home gets useful anomaly detection in hours instead of days: AUC 0.991 after 6 h vs 0.735 for the local model (synthetic homes). |
| **Adversarial robustness study** | Measured how the detector fails under noise, blur, darkness, fog and JPEG, and under a black-box adversarial patch. Darkness and motion blur are the real weaknesses, which points to IR lighting rather than software. |
| **Outdoor GPS** | NMEA parsing, geofence alerts, and live position when a lifted robot is being carried away. |

The roadmap is on the [roadmap whiteboard](https://claude.ai/artifact/V6fL7jS8PX9U4pL1zUfuys).

## Quick start: on your laptop, no hardware

Requires Python 3.11 or 3.12 (Windows, macOS or Linux).

```bash
git clone https://github.com/rangarajusaivivek/Guardian-Drive-AI-Security-System.git guardian-drive && cd guardian-drive
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
guardian-drive download-model           # detection (6 MB) + pose (3 MB) models
guardian-drive run --sim                # simulated robot + synthetic scene
```

The first run prints a one-time dashboard password and creates a self-signed TLS certificate. Open **https://localhost:8443**. Your browser will warn about the self-signed certificate; that's expected. Use the **Simulator** panel to send in an intruder, make a person fall, cover the camera, drop an obstacle, sound a smoke alarm, break glass, pick the robot up or drain its battery. The **Robot & map** panel sends the robot to rooms in the simulated flat.

Other ways to run it:

```bash
guardian-drive run --hil                      # hardware-in-the-loop: real GPIO driver code on simulated pins
guardian-drive run --camera opencv            # your laptop webcam + real AI
guardian-drive run --video path/to/clip.mp4   # any video file (loops)
guardian-drive selftest                       # check camera, model, motors, sensor
guardian-drive range                          # attack lab: original design vs Guardian Drive
guardian-drive evidence verify                # check the signed evidence chain
guardian-drive link-camera porch --place front_door   # v4: let a fixed camera dispatch the robot
guardian-drive puf evaluate                   # v4: PUF reliability / uniqueness metrics
docker compose up --build                     # the whole thing in a container
python -m pytest                              # 104 tests
```

![Simulator mode](docs/images/simulator.jpg)

## On the Raspberry Pi

1. Flash **Raspberry Pi OS (64-bit)** and enable SSH. A Pi 4 (4 GB) or Pi 5 is recommended.
2. Build the robot: see **[docs/HARDWARE.md](docs/HARDWARE.md)** for the parts list, wiring diagram and power design.
3. Install:
   ```bash
   git clone https://github.com/rangarajusaivivek/Guardian-Drive-AI-Security-System.git ~/guardian-drive && cd ~/guardian-drive
   ./scripts/install.sh
   ```
   The installer handles apt packages, a NumPy-compatible virtualenv for picamera2, the model download, the TLS certificate, your password, a hardware self-test, and a sandboxed systemd service that starts on boot.
4. Open `https://<pi-ip>:8443`. For access away from home, use **Tailscale or WireGuard**. Never port-forward the dashboard (see [docs/SECURITY.md](docs/SECURITY.md)).

## Results

> Simulation and dataset results, not from a physical robot yet. The AI was measured on real video and on two public datasets (GMDCSA-24 real falls, ESC-50 sounds) on a desktop-class CPU (2-core Xeon). Drive, navigation and alert behaviour comes from **hardware-in-the-loop and robot simulation**: the real Raspberry Pi GPIO driver code runs on simulated pins, and the real navigation stack drives a simulated robot. The PUF is emulated and the federated homes are synthetic. Full methodology and caveats are in **[docs/RESULTS.md](docs/RESULTS.md)**.

| Capability | Result |
|---|---|
| AI detection latency (SSD-MobileNet v2, real pedestrian video) | **17.1 ms** mean, 27.3 ms p95 |
| Tracker identity switches cut by confidence hysteresis | **23% fewer** |
| Intruder enters restricted zone → alert | **202 ms** median (10/10) |
| Loitering (8 s threshold) → alert | 8.12 s (5/5) |
| Camera covered → tamper alert | 2.1 s (2 s confirmation by design) |
| False alerts from 6 daytime walk-bys | **0** |
| Connection lost → motors stopped (500 ms watchdog) | **504 ms** median, 517 ms worst |
| Obstacle at 15 cm → forward motion blocked | 190 ms |
| ML anomaly model (synthetic data) | 65% recall, 2.8% false positives |
| **v2** Person collapses → "possible fall" alert (security disarmed) | **610 ms** (5/5) |
| **v2** Stays down → "person down" alert (5 s setting) | 5.62 s |
| **v2** Pose estimation per person (standing people classified upright) | 4.9 ms (100%) |
| **v2** Encrypt + sign + store an alert snapshot / verify 500 chain entries | 2.8 ms / 0.09 s |
| **v2** Attack lab: 7 attacks | original design **6/7 compromised**, Guardian Drive **0/7** |
| **v3** Real falls (GMDCSA-24, leave-subjects-out) | sensitivity **78.5%**, specificity 85.2%, F1 0.81 (v2 rules: 32.9% sensitivity) |
| **v3** Smoke/CO alarm pattern detector (ESC-50, 2,000 clips) | **0 false alarms** |
| **v3** Glass break (ESC-50, 5-fold) | AUC 0.976; recall 42.5% at 1.2% false alarms |
| **v3** Autonomous navigation + docking (simulation) | 5/5 goto missions and self-docked; localisation error ~1 cm vs up to 35 cm odometry drift; 0 collisions |
| **v4** PUF key reconstruction, -20 to 85 °C (emulated, 20 chips) | **0 failures**; 50.1% inter-chip distance; clones recover 0/190 keys |
| **v4** Federated baseline: new home after 6 h (synthetic homes) | AUC **0.991** vs 0.735 local-only; 0.976 with DP ε = 1 |
| **v4** Detector under heavy blur / near-darkness / adversarial patch | 10% / 0.3% recall; patch hides 20% of people |

![Motor outputs read back from simulated GPIO pins](docs/images/pin_trace.png)

The HIL simulation caught three bugs that the unit tests and plain simulator missed:
- A blocking sensor read had doubled the watchdog stop time, to 666 ms.
- A start-up "no echo" reading was blocking forward driving.
- The PWM wiring docs were wrong.

All three are fixed. See [docs/RESULTS.md](docs/RESULTS.md#bugs-the-hil-simulation-caught).

## Architecture

```mermaid
flowchart LR
    CAM[Pi Camera / USB / video / synthetic] --> GRAB[Capture thread<br/>latest frame only]
    GRAB --> MOT[Motion + tamper<br/>every frame]
    GRAB --> DET[TFLite SSD-MobileNet<br/>every Nth frame]
    DET --> TRK[IoU tracker<br/>IDs, dwell, speed]
    MOT --> ANOM[Isolation Forest<br/>activity windows]
    TRK --> ENG[Threat engine<br/>rules + zones + quiet hours]
    ANOM --> ENG
    MOT --> ENG
    ENG -->|alert| EVT[(SQLite events<br/>+ snapshots)]
    ENG -->|alert| PUSH[ntfy / webhook]
    ENG -->|pause| DRV
    ENG --> OVL[Annotated frame] --> MJPEG[MJPEG stream]
    ENG --> WS[WebSocket telemetry]
    UI[Browser dashboard] <-->|TLS + session + CSRF| API[FastAPI]
    UI <-->|drive cmds 10 Hz| WS
    WS --> DRV[Drive controller<br/>watchdog, obstacle stop, e-stop, patrol]
    DRV --> HW[L298N motors / HC-SR04]
```

More detail on threading, scoring and the ML model: **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

## Threat scoring

| Signal | Score | Night bonus (+25) |
|---|---|---|
| Person seen (armed) | 30 | yes |
| Vehicle | 20 | yes |
| Person inside a restricted zone | 60 | yes |
| Loitering past `loiter_seconds` | 60-90 | yes |
| Possible knife or bat near a person | 75 | |
| Camera covered, blinded or blurred | 70 | |
| ML activity anomaly | 40-70 | |

An alert fires when a score reaches `alert_threshold` (default 60). Everything is tunable in `config/guardian.toml`.

## Security at a glance

The original project this replaces (Arduino + ESP8266) accepted unauthenticated `GET /?robot=FWD` requests from anyone on the network. A single `<img>` tag on any web page could drive it. Guardian Drive treats the robot as an internet-facing device:

- **Transport:** TLS everywhere, with an auto-generated certificate (SANs for hostname, `.local` and LAN IP) and HSTS.
- **Authentication:** scrypt password hashes, 256-bit session tokens stored only as hashes, 12 h expiry, per-IP lockout after 5 failures.
- **Request integrity:** SameSite=Strict cookies plus a CSRF token on every state change, and an Origin check on WebSocket upgrades.
- **Input safety:** JSON size limits, zone validation, finite-number checks on motor commands, and path-traversal-safe snapshot serving. The UI renders data only through `textContent`.
- **Physical safety:** 500 ms dead-man watchdog, stop on disconnect, speed cap, obstacle stop and a latched e-stop.
- **Accountability:** an audit log of logins, failed logins, arm/disarm, zone edits, e-stops, patrols and control takeovers.
- **Host:** a systemd sandbox (read-only filesystem except `data/`, no capabilities, `NoNewPrivileges`).

Full threat model, the attack analysis of the original design, and residual risks are in **[docs/SECURITY.md](docs/SECURITY.md)**.

## Testing and automation

| Layer | How |
|---|---|
| Unit and integration | 104 pytest tests: drive safety, HIL GPIO, vision, care mode, threats, ML, evidence tampering, 2FA, auth, API, WebSocket, attack lab, navigation, sound, backup alerts, camera link, PUF, federated aggregation, GPS |
| Hardware-in-the-loop | real gpiozero driver code on mock pins and an emulated HC-SR04 (`guardian-drive run --hil`) |
| Security | `guardian-drive range` (fails CI if Guardian Drive is compromised by any attack), bandit, pip-audit |
| Performance and research | `benchmarks/run_results.py` regenerates [docs/RESULTS.md](docs/RESULTS.md); dataset, navigation, PUF, federated and robustness benchmarks each have their own script in `benchmarks/` |
| Packaging | Docker image built and smoke-tested on every push |

## Project layout

```
guardian_drive/
  __main__.py        CLI: run, set-password, download-model, gen-cert, train-anomaly, selftest, link-camera, puf
  config.py          TOML config with typed defaults
  pipeline.py        real-time orchestrator, overlay rendering, event bus
  drive.py           motor safety layer: watchdog, obstacle stop, e-stop, patrol
  hil.py             hardware-in-the-loop: gpiozero mock pins + emulated HC-SR04
  evidence.py        v2: AES-GCM vault, signed hash chain, export bundle, clip format
  range/             v2: legacy firmware emulation + attack scorecard (localhost only)
  storage.py         SQLite events + audit log, snapshots, retention
  alerts.py          ntfy / webhook notifications (background thread)
  alerts_backup.py   v3: SMS / LoRa backup channels + outbox
  audio.py           v3: smoke/CO alarm patterns, glass-break model, loudness
  autonomy/          v3: sim world, occupancy grid + A*, ICP localisation, AprilTag docking, navigator
  camera_link.py     v4: HMAC-signed fixed-camera alerts -> investigations
  hardware/          camera, motors, ultrasonic; v3 lidar, encoders, IMU, battery, cliff; v4 GPS
  vision/            TFLite detector (+ Edge TPU), motion, tracker, tamper, posture, learned fall model (v3)
  security/          threat engine, zones, anomaly model; v4 PUF identity, federated learning
  web/               FastAPI app, auth, TOTP 2FA, static dashboard (vanilla JS, strict CSP)
tests/               104 tests
benchmarks/          run_results.py (docs/RESULTS.md) + fall, sound, navigation, PUF, federated, robustness
models/              fall_gbm.json, glass_gbm.json (v3, JSON - no pickle); detection models are downloaded
scripts/install.sh   one-shot Raspberry Pi installer
.github/workflows/   CI: tests (Linux + Windows), attack lab, bandit, pip-audit, benchmarks, Docker
Dockerfile, docker-compose.yml, Makefile
deploy/              hardened systemd unit
docs/                hardware build, architecture, security
```

## Configuration

Copy `config/guardian.example.toml` to `config/guardian.toml`. Every option is commented. The ones people change most often:

- `[threats] quiet_start / quiet_end / loiter_seconds / alert_threshold`
- `[threats.zones]`, or draw zones in the dashboard
- `[alerts] ntfy_url`: e.g. `https://ntfy.sh/<long-random-topic>`, then subscribe in the ntfy app
- `[drive]`: GPIO pins, `max_speed`, `patrol_route`
- `[camera] rotate_180`, if your camera is mounted upside down
- `[care] down_seconds`, `alert_when_disarmed`: fall detection (v2)
- `[privacy] blur_people`, `[[privacy.masks]]`: privacy (v2), also editable in the dashboard
- `[evidence] encrypt`, `clips`, `retention_days`: evidence (v2)
- `[autonomy]`: lidar port, encoder pins, cliff pins, battery thresholds, `[[autonomy.places]]` (v3)
- `[audio]`, and `[alerts] sms_port / lora_port` for backup alerts (v3)
- `[v4]`: linked cameras, GPS geofence, PUF identity

Secrets (the password hash, and optional `ntfy_token` / `webhook_secret`) live in `data/secrets.toml`, which is git-ignored.

## Roadmap

See the [roadmap whiteboard](https://claude.ai/artifact/V6fL7jS8PX9U4pL1zUfuys). v1 to v4 are built and tested in simulation. The next step is the physical robot: build it from [docs/HARDWARE.md](docs/HARDWARE.md), map a real home, and replace the simulated numbers in RESULTS with measured ones. Research follow-ups: a real SRAM PUF source, a BCH-code fuzzy extractor for long lifetimes, dropout-tolerant secure aggregation, and IR night vision.

## License

MIT © 2026 Rangaraju Sai Vivek. The detection and pose models are from [google-coral/test_data](https://github.com/google-coral/test_data) (Apache-2.0) and are downloaded at install time, not bundled. The fall and glass-break models in `models/` were trained by this project on GMDCSA-24 (Alam et al., 2024) and ESC-50 (Piczak, 2015); no dataset media is included in this repository. ESC-50 is licensed CC BY-NC 3.0, so treat `models/glass_gbm.json` as non-commercial (see [models/README.md](models/README.md)).

Use this system only to monitor property you own or are authorised to protect. Follow local laws on video recording and notify people where required.
