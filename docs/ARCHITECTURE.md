# Architecture

## Threads and data flow

| Thread | Job | Rate |
|---|---|---|
| `camera-capture` | Grabs frames and keeps **only the latest**. A slow consumer never builds up lag. | camera fps (20) |
| `guardian-pipeline` | Motion mask, tamper check, AI detection (every Nth frame), tracking, threat scoring, overlay, JPEG encode | as fast as frames arrive |
| `drive-sensor` | Reads the ultrasonic sensor (can block for tens of ms) | ~30 Hz |
| `drive-watchdog` | Stops motors on command timeout or obstacle. Never waits on I/O. | 50 Hz |
| `patrol` | Steps through the patrol route; obeys pauses | 20 Hz while patrolling |
| `notifier` | Sends ntfy / webhook alerts from a bounded queue | on demand |
| `anomaly-train` | Fits the Isolation Forest in the background | on demand |
| asyncio (uvicorn) | HTTP API, MJPEG streams, WebSockets | |

The pipeline thread talks to WebSocket clients through `EventBus`, which hands messages to each client's asyncio loop with `call_soon_threadsafe`. Every client has a bounded queue, and a slow client drops its oldest messages instead of slowing the robot.

## v2 pipeline stages

Per frame, in order:

1. **Privacy masks.** Masked polygons are blacked out before anything else sees the frame. Detections whose centre falls inside a mask are also dropped, whichever detector produced them.
2. Motion, tamper check, detection and tracking (unchanged from v1).
3. **Posture.** For up to 3 tracked people per detection frame, the largest first, MoveNet Lightning runs on a square crop (about 5 ms each). The torso angle from vertical decides upright or lying, with 55° and above counting as lying. Without a confident pose, the box shape (wider than tall) decides. A state change needs 3 consecutive agreeing frames.
4. **Fall logic.** *(v3: a learned model now decides; see below.)* A change from upright to lying within 2 s, with the top of the box dropping by at least 25% of the upright height, counts as a fall: one `fall_detected` alert per episode. Lying for `down_seconds` raises `person_down`, which repeats each cooldown. Slowly lying down on a sofa is not a fall. People the tracker no longer sees produce no alerts.
5. Threat scoring. Care threats bypass "disarmed" when `alert_when_disarmed` is set.
6. **Evidence.** Each alert saves a snapshot (AES-GCM encrypted) and adds an `event` entry to the signed chain. A clip recorder keeps a rolling buffer of the last N seconds of JPEG frames, keeps recording for N seconds after the alert, and then writes a `.gdclip`: encrypted, chained, and played in the dashboard as MJPEG.
7. **Overlay.** Live-view blurring is applied when `blur_people` is `stream` and no threat is active, or always when it is `everywhere`.

The tracker also matches people by **foot position**. When someone falls, their box changes from tall to wide, but their feet stay put. Without this, a fall used to create a new identity and hide the fall itself. A regression test covers it.

## Detection

- **Model:** SSD-MobileNet v2, COCO, int8 quantised, 300x300 input, with the `TFLite_Detection_PostProcess` op (NMS runs inside the model).
- **Runtime:** LiteRT (`ai-edge-litert`, the successor to `tflite-runtime`) with the XNNPACK CPU delegate. `tflite_runtime` and `tensorflow.lite` are used as fallbacks.
- **Output mapping:** identified by tensor shape, and verified on the first non-empty result. Models that export scores and classes in a different order still work.
- **Hysteresis:** the detector returns boxes down to `min_confidence - 0.15`. The tracker uses those weaker boxes to **continue** existing tracks but never to **start** new ones. On the OpenCV pedestrian sample this cut track-ID churn by about 24% (34 to 26 IDs over 400 frames).
- **Fallbacks:** with no model installed, a MOG2 background-subtraction detector reports generic `motion` blobs. With the synthetic camera, a ground-truth detector stands in for the network so the full pipeline can be tested.

## Tracking

Greedy IoU matching (threshold 0.2), with a centre-distance fallback for fast or small objects, label-consistent matching, `min_hits=2` before a track counts, and up to 15 missed detections before a track is dropped. Each track keeps a 60-point history for its speed estimate and records which zones it entered.

## Threat engine

Inputs for one frame: detections with track IDs, confirmed tracks, tamper state, and an anomaly result (once per window). The engine emits `Threat` objects with a score from 0 to 100. A threat at or above `alert_threshold` becomes an alert, unless it is in cooldown:

- `zone_intrusion`: cooldown per **zone**, so one alert per intrusion episode even if the tracker re-identifies the person
- `loitering`: cooldown per **person**
- everything else: cooldown per **type**

The dashboard's threat level is `max(recent scores)`, decaying with a 10 s half-life. It is clamped so that a clock jump backwards (common on a Pi with no RTC at boot) cannot break the maths. A test covers this case.

When disarmed, threats are still computed and drawn, but only `camera_tamper` raises the level or alerts.

## Anomaly model

Each `window_seconds` window (default 60 s, recorded only while the robot is stationary) becomes a vector:

| Feature | Meaning |
|---|---|
| `hour_sin`, `hour_cos` | time of day on a circle (23:59 is next to 00:00) |
| `weekend` | 0/1 |
| `mean_people`, `max_people` | occupancy |
| `new_tracks` | distinct objects seen |
| `mean_motion`, `max_motion` | fraction of pixels moving |
| `mean_speed` | average track speed |
| `dwell_max` | longest person dwell (minutes, capped) |

The model is `StandardScaler` followed by `IsolationForest(n_estimators=150, contamination=0.03)`. It trains automatically after `min_training_samples` windows (default 120, about 2 hours) and retrains every 60 new normal windows. Windows the model flags as anomalous are **not** added to the training set, so a sustained intrusion can't teach the model that it's normal. Samples persist in `data/anomaly/samples.jsonl` and the model in `model.joblib`.

The unit test trains on 12 simulated days, with busy daytimes and still nights. It checks that a busy 3 a.m. window is flagged while a quiet 3 a.m. window is not.

## Storage

SQLite in WAL mode (`data/guardian.db`) holds `events` (threat, score, severity, snapshot file name, acknowledged flag) and `audit`. Snapshots are JPEGs in `data/snapshots/`. Data older than 30 days is pruned hourly.

## Web API

| Method | Path | Auth | Purpose |
|---|---|---|---|
| GET | `/healthz` | none | liveness |
| POST | `/api/login` | none (rate-limited) | password, then session cookie + CSRF token |
| POST | `/api/logout` | session + CSRF | revoke session |
| GET | `/api/session` | session | CSRF token |
| GET | `/api/status` | session | telemetry snapshot |
| GET | `/api/stream.mjpg` | session | live annotated video (max 4 viewers) |
| GET | `/api/snapshot.jpg` | session | current frame |
| GET | `/api/events` | session | alert history + 24 h stats |
| POST | `/api/events/{id}/ack` | session + CSRF | acknowledge |
| GET | `/api/events/{id}/snapshot` | session | alert image |
| GET/PUT | `/api/zones` | session (+CSRF for PUT) | restricted zones |
| POST | `/api/mode` | session + CSRF | arm / disarm |
| POST | `/api/patrol` | session + CSRF | start / stop patrol |
| POST | `/api/estop` | session + CSRF | engage / release e-stop |
| POST | `/api/sim` | session + CSRF | simulator scenarios |
| GET | `/api/audit` | session | audit log |
| GET | `/api/auth-config` | none | whether the login page should show the 2FA field |
| GET | `/api/events/{id}/clip.mjpg` | session | alert clip, played at its recorded frame rate |
| GET | `/api/evidence/verify` | session | verify the signed chain and every file |
| POST | `/api/evidence/export` | session + CSRF | zip: chain, files, public key, standalone verifier |
| GET/PUT | `/api/privacy` | session (+CSRF for PUT) | blur mode and privacy masks |
| GET | `/api/nav` | session | v3: pose, mission, planned path, battery, places |
| POST | `/api/mission` | session + CSRF | v3: `goto` / `investigate` / `patrol` / `dock` / `cancel` |
| GET | `/api/map.png`, `/api/map.json` | session | v3: occupancy map image and its resolution |
| POST | `/api/camera-alert` | HMAC per camera | v4: a fixed camera asks the robot to investigate |
| GET | `/api/attest?nonce=` | none (signed answer) | v4: PUF-backed attestation of device and firmware |
| WS | `/ws` | session + same Origin | telemetry and events out; `drive` / `stop` / `ping` in |

WebSocket drive messages are `{"type":"drive","left":-1..1,"right":-1..1}` at 10 Hz. That stream doubles as the dead-man heartbeat: when messages stop, the watchdog stops the motors.

## v3: autonomy, sound and backup alerts

```mermaid
flowchart LR
    LID[Lidar scan] --> LOC[Localizer<br/>odometry predict + ICP correct]
    ODO[Wheel encoders] --> LOC
    LOC --> NAV[Navigator<br/>missions, A*, pure pursuit]
    MAP[(Occupancy grid)] --> NAV
    LID -->|live obstacles| NAV
    CAMV[Camera] --> TAG[AprilTag 36h11] --> DOCK[Docking controller]
    NAV --> DOCK
    NAV --> DRV[Drive controller<br/>watchdog, obstacle, cliff, e-stop]
    BAT[INA219 battery] --> NAV
    IMU[MPU-6050] --> MG[MotionGuard<br/>lifted / tipped / impact] --> DRV
    CLF[Cliff IR sensors] --> DRV
    MIC[Microphone] --> SND[SoundMonitor<br/>T3/T4 patterns, glass GBM, loudness]
    MG --> ENG[Threat engine]
    SND --> ENG
    ENG -->|internet down| BK[SMS / LoRa + outbox]
```

| Thread | Job | Rate |
|---|---|---|
| `navigator` | localisation, replanning (1 Hz or when blocked), pure pursuit, docking, auto-dock on low battery | 10 Hz |
| `motion-guard` | IMU: lifted (sustained vertical acceleration), tipped (> 45°), impacts; stops the motors | 50 Hz |
| `audio` | 0.5 s blocks from the microphone into the three sound detectors | 2 Hz |

- **Mapping.** `OccupancyGrid` stores log-odds at 5 cm. On a real robot `integrate_scan` builds it while you drive the robot around once by hand (`map_path` saves it); the simulator starts from the true floor plan. Planning uses the map inflated by the robot radius plus a margin; if the robot starts inside the inflated band (next to a wall), A* starts from the nearest free cell.
- **Localisation.** Odometry predicts; every scan is matched to the map with point-to-point ICP (k-d tree). A correction is accepted only if at least half the scan points match, and it moves the pose by less than 0.5 m and 0.5 rad. This gating stops one bad scan (a person standing next to the robot) from teleporting it.
- **Docking.** The dock carries an AprilTag. The robot drives to `dock_approach`, turns to face the dock, then visually servos on the tag's bearing and apparent size, creeps in until charging is detected, and backs off and retries up to 3 times.
- **Missions.** `goto`, `patrol` (loops through rooms, dwelling at each), `dock` and `investigate`. Below `low_battery_pct` the current mission is suspended, the robot docks, and a suspended patrol resumes at `resume_battery_pct`. Manual driving or an e-stop cancels the mission; an alert pauses it for 20 s.
- **Cliff safety** lives in the drive controller, not the navigator: if a cliff sensor fires (or its wire comes loose, or the read fails), motion in that direction is refused even under manual control.
- **Fall model (v3).** `vision/fall_model.py` computes 12 features of a person's track over a 2 s window (how far the top of the box dropped, aspect-ratio change, centre drop speed, torso angle, ...) and a gradient-boosted classifier exported as JSON scores it. It fires on two consecutive windows above the threshold or one very confident window. Rest zones suppress `person_down`; a person who falls and then disappears from view escalates instead of being forgotten.
- **Backup alerts.** If an alert can't reach the internet, it goes out over SMS (critical and high only) and LoRa (all), and is queued in `data/outbox.jsonl` for delivery when the connection returns. LoRa packets carry an HMAC tag so the base station can reject forged alerts.

## v4: fleet link, identity, federated learning

- **Camera link.** `camera_link.py` verifies `X-GD-Signature: sha256=HMAC(secret, timestamp + "." + body)` with a per-camera secret, rejects timestamps more than 60 s off and replays of a seen signature, maps the camera to a place, and starts an `investigate` mission. On arrival the robot looks for `look_seconds`: a person seen produces `intruder_confirmed` (score 95); otherwise the investigation closes as `nothing_found`.
- **PUF identity.** `security/puf.py`: SRAM PUF (emulated, or a raw dump from an external chip), fuzzy extractor (stable-cell masking + repetition code), Ed25519 identity derived from the key, and attestation over a verifier nonce, the firmware hash and a timestamp. The helper data in `data/puf_helper.json` is public; the key is never stored.
- **Federated baseline.** `security/federated.py`: per-bucket sufficient statistics, clipping + Gaussian-mechanism DP, pairwise-mask secure aggregation, and a shrinkage model that blends the federated prior with local data. `benchmarks/federated_sim.py` is the end-to-end simulation.
- **GPS.** `hardware/gps.py` checks NMEA checksums, parses GGA/RMC, and turns fixes into `geofence_exit` (debounced over 3 fixes, ignoring poor fixes) and `robot_moving_while_lifted` (IMU says lifted and GPS moved more than 25 m) - the theft-tracking case.
- **Coral Edge TPU.** `detector.accelerator = "edgetpu"` loads the `_edgetpu` model through the `libedgetpu` delegate and falls back to the CPU if the accelerator or model is missing.
