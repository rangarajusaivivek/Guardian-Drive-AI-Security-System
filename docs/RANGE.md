# Guardian Range: attack the original design, then try the same on Guardian Drive

A hands-on IoT security lab built from this project's own history. The 2017 version of this robot (Arduino Uno +
ESP8266 AT firmware) is emulated faithfully: no authentication, plain HTTP, `GET /?robot=FWD` commands, five
connection slots that are never released, no watchdog. Guardian Drive runs next to it. The same seven attacks are
fired at both, and a scorecard shows what each design let through.

```bash
guardian-drive range                              # run all attacks, print the scorecard
guardian-drive range --report docs/RANGE_RESULTS.md
```

**Scope and safety:** both targets bind to `127.0.0.1`, and every attack refuses any other address
(`guardian_drive/range/__init__.py: require_loopback`). This is a lab for your own machine and the robot you own.
CI runs it on every push and **fails the build if Guardian Drive is compromised by any attack**, so a regression in
authentication, CSRF, origin checks, watchdog or lockout can't ship silently.

## Scorecard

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

## The attacks, and what stops them

| # | Attack | Why the original falls | Guardian Drive control | Where |
|---|---|---|---|---|
| 1 | **Unauthenticated control** | Any device on the Wi-Fi can send `GET /?robot=FWD` | Session required on every route; WebSocket closes with 4401 without one | `web/app.py` |
| 2 | **Cross-site request forgery** | A web page the owner visits can embed `<img src="http://192.168.1.254/?robot=FWD">`; the browser sends it | State changes need a CSRF token the attacker's page can't read; WebSocket upgrades must come from the same origin; cookies are SameSite=Strict | `csrf_session`, `origin_ok` |
| 3 | **Sniff and replay** | Commands travel in plaintext and carry no nonce or session | TLS only; sessions are revoked server-side at logout, so a captured cookie stops working | `generate_cert`, `SessionStore` |
| 4 | **Connection exhaustion** | The firmware never sends `AT+CIPCLOSE`, so 5 idle sockets fill every link slot and the owner's STOP is dropped | An asyncio server handles many connections; idle sockets don't block the owner | uvicorn |
| 5 | **Runaway on link loss** | Motors hold the last command forever; jam the Wi-Fi mid-"forward" and the robot keeps going | Stops the moment the driver's connection closes; 500 ms dead-man watchdog as backup | `drive.py` |
| 6 | **Malicious motor values** | (No speed control at all: only full speed or stop) | Server-side cap; NaN or infinity becomes stop. A test found that `min(1, NaN) == 1` in Python before this fix | `DriveController._apply` |
| 7 | **Password brute force** | There is no password, so nothing to guess | scrypt hashes, per-IP lockout after 5 failures (even the right password is refused while locked), optional TOTP 2FA | `LoginLimiter`, `totp.py` |

## Exercises

1. **Read the wire.** Run a packet capture on `lo` (Wireshark or `tcpdump -i lo -A port <legacy port>`) while the
   lab runs: the legacy commands are plain text. The Guardian Drive traffic is a TLS handshake followed by
   ciphertext.
2. **Write the CSRF page.** Serve a one-line HTML page with an `<img>` pointing at the legacy port and open it in
   a browser. Then try the equivalent against Guardian Drive: what does the browser refuse to send, and what does
   the server refuse to accept?
3. **Break a control on purpose.** Comment out the `origin_ok` check in `web/app.py` and rerun `guardian-drive
   range`. Then remove `csrf_session` from one route. Watch the scorecard (and the CI gate) catch it.
4. **Tamper with evidence.** Trigger a few alerts in the simulator, then edit a row in the `evidence` table of
   `data/guardian.db` or overwrite a snapshot file. Run `guardian-drive evidence verify`: it names the first broken
   entry. Try re-computing the hash yourself: the Ed25519 signature still fails without the robot's key.
5. **Fix the original.** Patch `legacy_server.py` the way the 2017 firmware could have been fixed (a shared secret,
   closing connections, a timeout stop) and see which attacks still work, and why some (sniffing, CSRF with a shared
   secret in the URL) need TLS and a real session design.
