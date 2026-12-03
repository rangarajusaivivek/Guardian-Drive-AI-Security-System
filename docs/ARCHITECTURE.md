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
| WS | `/ws` | session + same Origin | telemetry and events out; `drive` / `stop` / `ping` in |

WebSocket drive messages are `{"type":"drive","left":-1..1,"right":-1..1}` at 10 Hz. That stream doubles as the dead-man heartbeat: when messages stop, the watchdog stops the motors.
