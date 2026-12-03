# Security

Guardian Drive is a camera that moves and watches a home. A compromise means someone else can watch your home, drive the robot, or blind it before a break-in. This document covers the threat model, what the original design got wrong, and how each risk is handled.

## 1. Attacking the original design

The 2017-era project this replaces was an Arduino Uno plus an ESP8266 running AT firmware, controlled by URLs like `http://192.168.1.254/?robot=FWD`.

| # | Weakness | How it's exploited | Impact |
|---|---|---|---|
| O1 | **No authentication** | Anyone on the Wi-Fi sends `GET /?robot=FWD` | Full control of the robot |
| O2 | **Cross-site request forgery via GET** | Any web page the owner visits contains `<img src="http://192.168.1.254/?robot=FWD">` | Remote drive-by control from the internet, through the owner's own browser |
| O3 | **Plaintext HTTP** | Passive sniffing on the LAN or open Wi-Fi | Commands visible; trivially replayable |
| O4 | **Replay** | Re-send any captured command | Same as O1 |
| O5 | **No dead-man stop** | Jam or deauth the Wi-Fi mid-command (802.11 deauth frames are unauthenticated on WPA2 without PMF) | The robot keeps driving into whatever is ahead |
| O6 | **Connection exhaustion** | Open a few TCP connections and never close them. The firmware never sends `AT+CIPCLOSE`, so the ESP8266's ~5 link slots fill up | Owner locked out (DoS) |
| O7 | **Wi-Fi credentials hard-coded in firmware** | Read the flash or the source | Pivot into the home network |
| O8 | **Fixed static IP, no discovery protection** | Trivial to find and target | Eases O1-O6 |
| O9 | **"Spy camera" never implemented** | No video path at all | The security function itself was missing |

## 2. Threat model for Guardian Drive

**Assets:** the live video and snapshots (privacy); control of the motors (physical safety); the robot's availability while armed (security function); the dashboard credentials; the home network the Pi sits on.

**Adversaries:**
- **A1:** an opportunist on the same Wi-Fi (a guest, or a compromised IoT device)
- **A2:** a malicious website the owner visits (CSRF / cross-site WebSocket hijacking)
- **A3:** an internet attacker, if the dashboard is exposed
- **A4:** a physical intruder trying to blind or avoid the robot

**Trust boundaries:** browser ↔ Pi (network); Pi ↔ ntfy/webhook (internet); web process ↔ OS (sandbox).

## 3. Controls

| Risk | Control | Where |
|---|---|---|
| Eavesdropping, tampering in transit (O3) | TLS on by default; a self-signed ECDSA P-256 certificate is generated on first run with SANs for hostname, `.local` and LAN IPs; its fingerprint is printed so you can verify it; HSTS. Plain HTTP needs an explicit `--insecure-http` flag and logs a warning. | `__main__.py: generate_cert`, `web/app.py` |
| Unauthorised control (O1, A1) | Password login (plus optional TOTP 2FA in v2); scrypt (N=2^14, r=8, p=1, 16-byte salt); constant-time compare; minimum 10 characters. First run creates a random password, shown once. | `web/auth.py` |
| Brute force (A1, A3) | Per-IP lockout after 5 failures in 15 min, plus a 0.5 s delay on every failure. Failures are audit-logged. | `LoginLimiter` |
| Session theft | 256-bit random tokens; only SHA-256 hashes are stored server-side; cookie is `HttpOnly`, `Secure`, `SameSite=Strict`; 12 h expiry; logout revokes server-side. | `SessionStore` |
| CSRF (O2, A2) | All state changes are POST/PUT requiring an `X-CSRF-Token` header tied to the session. A cross-site page can't read it or set custom headers. SameSite=Strict adds a second layer. | `csrf_session` |
| Cross-site WebSocket hijacking (A2) | The WS upgrade requires a valid session **and** an `Origin` header that matches `Host`, otherwise it closes with 4401. | `/ws` handler |
| XSS | Strict CSP (`script-src 'self'`, no inline script or style, `frame-ancestors 'none'`). The UI writes server data only with `textContent`. Zone names are length-limited and validated. | `security_headers`, `app.js` |
| Clickjacking | `X-Frame-Options: DENY` + CSP `frame-ancestors 'none'` | middleware |
| Replay (O4) | TLS prevents capture. Sessions are bound to the cookie and expire. The drive channel lives inside an authenticated WebSocket. | |
| Malicious motor values | Server-side clamp **after** a finite-number check. A test proved that `min(1, NaN) == 1` in Python, which would have meant full speed, and the bug is fixed. A server-side `max_speed` cap applies. | `drive.py` |
| Robot runs away (O5) | 500 ms dead-man watchdog; stop when the driving client disconnects; latched e-stop; ultrasonic obstacle stop. | `drive.py`, `/ws` |
| Two operators fighting for control | Single-driver lock (2 s); takeovers are audit-logged. | `/ws` |
| DoS (O6) | At most 4 MJPEG viewers; WebSocket message size limit of 4 KB and a token-bucket rate limit (40 msg/s); JSON body size limits; bounded queues everywhere. | `web/app.py`, `pipeline.py` |
| Path traversal | Snapshots are served by event id; file names are validated and resolved inside the snapshot directory only. | `storage.snapshot_path` |
| Blinding or covering the camera (A4) | Tamper detector for covered, blinded or blurred lenses. It alerts **even when disarmed**. | `vision/tamper.py` |
| Avoiding rules (A4) | The Isolation Forest flags unusual activity that no rule names. | `security/anomaly.py` |
| Secrets in code (O7) | Secrets live in `data/secrets.toml` (mode 0600, git-ignored). The Pi's Wi-Fi is configured by the OS, not the app. | `web/auth.py` |
| Host compromise blast radius | The systemd sandbox can write only to `data/`; it has no capabilities, `NoNewPrivileges`, `ProtectSystem=strict`, `ProtectHome=read-only`, restricted address families, and `UMask=0077`. | `deploy/guardian-drive.service` |
| Repudiation | Audit log of logins, failed logins, logouts, arm/disarm, zone edits, e-stops, patrols, acknowledgements and control takeovers, with the client IP. | `storage.audit` |
| Alert spoofing to your webhook | Optional HMAC-SHA256 signature (`X-Guardian-Signature`) using `webhook_secret`. | `alerts.py` |

### v2 additions

| Risk | Control | Where |
|---|---|---|
| Stolen or phished password | Optional TOTP second factor (RFC 6238, 6 digits, plus or minus one step of drift). Each code works once (replay protection). The error never says which factor was wrong. | `web/totp.py`, `guardian-drive setup-2fa` |
| Evidence edited, deleted or swapped after an incident | Append-only hash chain over every alert, clip, audit action and retention purge. Each entry's hash covers the previous hash, the canonical entry and the SHA-256 of its files, and is signed with an Ed25519 key that never leaves the robot. `evidence verify` pinpoints the first bad entry. | `evidence.py` |
| Disputed evidence (chain of custody) | `evidence export` bundles entries, files, the public key and a standalone verifier, so anyone can check it without trusting the robot | `EvidenceChain.export` |
| Footage readable from copies or backups of `data/` | AES-256-GCM per file; the file name is bound as associated data, so renaming or swapping files fails authentication | `evidence.Vault` |
| Over-collection (privacy) | Privacy masks are applied before analysis, streaming and storage; optional person blurring; 30-day retention, with the purge itself recorded in the chain | `pipeline._apply_masks`, `annotate` |
| Security regressions | CI fails if the attack lab compromises Guardian Drive. bandit (high severity) and pip-audit run on every push. | `.github/workflows/ci.yml` |

**Honest limits of v2:**
- If the storage key sits on the same SD card (the default), encryption protects copies and backups, not someone who steals the whole card. For real protection, supply `GUARDIAN_STORAGE_KEY` from somewhere else, such as a systemd credential or a removable key.
- The signing key is also on the device. The chain proves that entries weren't altered by anyone who lacks that key. It can't stop someone who has root on the robot from creating new, fake entries. Hardware-backed keys (a secure element, or the PUF identity on the roadmap) would close that gap.
- Fall detection is assistive. v3 measures it on a public dataset of real (staged) falls; see RESULTS section 5.

### v3 and v4 additions

| Risk | Control | Where |
|---|---|---|
| Wi-Fi jammed or internet down during a break-in | Alerts fail over to SMS (critical/high) and LoRa (all) and queue in an outbox for later delivery | `alerts_backup.py` |
| Forged LoRa alert or "all clear" sent to the base station | Every packet carries a truncated HMAC-SHA256 tag keyed by `lora_secret`; `verify_lora` rejects altered or unsigned packets | `alerts_backup.LoraChannel`, `verify_lora` |
| Robot stolen (picked up and carried off) | IMU detects lifting and stops the motors; alert fires even when disarmed; with GPS, a `robot_moving_while_lifted` alert carries the live position | `MotionGuard`, `hardware/gps.py` |
| Robot drives down stairs or off a table | Cliff sensors block motion in that direction at the drive-controller level, below the navigator and manual control; a loose or failed sensor counts as a cliff | `drive.py` (`cliff`) |
| A fake camera alert lures the robot away from where the intruder really is | Per-camera HMAC over timestamp + body, 60 s freshness window, replay cache; unknown cameras rejected; no video ever returned on that endpoint | `camera_link.py`, `POST /api/camera-alert` |
| Cloned SD card impersonates the robot, or modified firmware | PUF-derived Ed25519 identity: the private key is re-derived at boot and never stored; `/api/attest` signs the verifier's nonce, the firmware hash and the time; `guardian-drive puf verify` checks it against the pinned public key and approved firmware hash | `security/puf.py` |
| Sharing activity data to train models leaks a household's routine | Only aggregate statistics leave the home, with DP noise (clipping + Gaussian mechanism) and pairwise masks so the server sees only the sum of all homes | `security/federated.py` |
| Adversarial patches / bad light blind the detector | Measured, not assumed (RESULTS section 6); sound events, the anomaly model and a second viewpoint do not depend on the detector | `benchmarks/robustness.py` |

**Honest limits of v3/v4:**
- SMS is not authenticated by the network (sender IDs can be spoofed); treat an SMS as "check the dashboard", and use LoRa with HMAC for anything automated at the base station. The LoRa tag is 32 bits and has no counter, so a captured packet can be replayed to the base station; add a sequence number if that matters.
- The camera-link secret is shared, not public-key based: whoever holds it can dispatch the robot. Keep it on the camera only, and rotate with `link-camera` if a camera is lost.
- The PUF is **emulated** in this repository. The attestation protocol and fuzzy extractor are real, but the security of the key on hardware depends on the SRAM source actually being unreadable by an attacker after boot.
- The secure aggregation here has no dropout recovery (a home that disappears mid-round breaks that round), and the DP accounting is per window per round, not across many rounds.

## 4. Remote access: do it right

**Do not port-forward 8443 on your router.** Even with all the controls above, exposing a camera to the whole internet invites constant scanning and makes any future bug critical. Instead:

- **Tailscale** (easiest): `curl -fsSL https://tailscale.com/install.sh | sh && sudo tailscale up` on the Pi, and install the app on your phone. You then reach `https://<pi-tailscale-name>:8443` from anywhere, end-to-end encrypted, and nobody else can.
- **WireGuard** on your router, if you prefer self-hosting.

## 5. Hardening the Pi itself

```bash
sudo passwd $USER                          # never keep a default password
# SSH: keys only
sudo sed -i 's/^#\?PasswordAuthentication.*/PasswordAuthentication no/' /etc/ssh/sshd_config && sudo systemctl restart ssh
# Firewall: SSH + dashboard from the LAN / tailnet only
sudo apt install -y ufw
sudo ufw default deny incoming && sudo ufw allow from 192.168.0.0/16 to any port 22,8443 proto tcp
sudo ufw allow in on tailscale0 && sudo ufw enable
# Automatic security updates
sudo apt install -y unattended-upgrades && sudo dpkg-reconfigure -plow unattended-upgrades
```

Also enable **WPA3** or **PMF (802.11w)** on your Wi-Fi if the router supports it. It defeats the deauthentication trick in O5.

## 6. Residual risks and known limitations

- **Self-signed certificate:** the first connection is trust-on-first-use, so verify the fingerprint printed by `gen-cert`. Tailscale's HTTPS certificates (`tailscale cert`) remove this.
- **Wi-Fi jamming:** this can't be prevented in software. The robot fails safe: the watchdog stops it, and recording and detection continue locally. With a modem or LoRa module (v3), alerts still get out over a different radio band; without one, they wait in the outbox.
- **Possible-weapon detection** relies on COCO's `knife` and `baseball bat` classes. It produces false positives and negatives and is labelled "possible ... verify visually". Never use it for automated action.
- **AI evasion:** adversarial clothing, crawling or extreme lighting can defeat the detector (measured in RESULTS section 6: a black-box patch hid 1 in 5 people; near-darkness hides almost everyone). Tamper detection, sound events and the anomaly model are partial backstops, not guarantees.
- **Physical theft of the Pi:** the SD card is not encrypted, so snapshots and the password hash (scrypt, salted) would be exposed. Store the robot securely, or use LUKS for `data/`.
- **Single user:** there is one shared password (now with optional 2FA) and no per-user roles yet.

## 7. Privacy and legal

Record only property you own or are authorised to protect. Many jurisdictions require notice signs and restrict audio or recording of neighbours and public spaces. Snapshots are deleted after 30 days by default (`EventStore.retention_days`).

## 8. Verifying the controls

`guardian-drive range` runs seven real attacks against the original design and Guardian Drive (see [RANGE.md](RANGE.md)). `python -m pytest tests/test_v2.py -v` covers evidence tampering (edit, delete, file swap, hash forgery without the key), the standalone export verifier, encryption at rest, the TOTP RFC 6238 test vector, replay and the 2FA login flow.

`python -m pytest tests/test_web.py tests/test_drive.py -v` exercises: authentication required on every route, cookie flags, security headers, brute-force lockout, CSRF rejection, zone input validation, cross-origin WebSocket rejection, anonymous WebSocket rejection, stop-on-disconnect, watchdog, speed cap, NaN injection, obstacle stop and e-stop latching.
