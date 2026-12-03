"""Command line interface.

    guardian-drive run              start the robot (web UI on https://<pi>:8443)
    guardian-drive set-password     set / change the dashboard password
    guardian-drive download-model   fetch the SSD-MobileNet v2 COCO detection model
    guardian-drive gen-cert         create a self-signed TLS certificate
    guardian-drive train-anomaly    (re)train the activity anomaly model now
    guardian-drive selftest         check camera, model, motors and sensors
    guardian-drive setup-2fa        enable TOTP two-factor login (v2)
    guardian-drive evidence verify  check the signed evidence chain (v2)
    guardian-drive evidence export  bundle evidence + standalone verifier (v2)
    guardian-drive range            run the legacy-vs-Guardian attack lab (v2)
"""
from __future__ import annotations

import argparse
import getpass
import ipaddress
import logging
import os
import secrets as pysecrets
import socket
import sys
import time
import urllib.request
from pathlib import Path

from . import __version__
from .config import Config, is_raspberry_pi, load_config, use_real_hardware

log = logging.getLogger("guardian_drive")

MODEL_BASE = "https://raw.githubusercontent.com/google-coral/test_data/master/"
MODEL_FILES = {
    "ssd_mobilenet_v2_coco_quant_postprocess.tflite": 5_000_000,  # expected minimum size in bytes
    "coco_labels.txt": 500,
    "movenet_single_pose_lightning_ptq.tflite": 2_000_000,  # v2 pose model (fall detection)
}


def setup_logging(level: str) -> None:
    logging.basicConfig(level=getattr(logging, level.upper(), logging.INFO),
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S")


def secrets_path(cfg: Config) -> Path:
    return cfg.data_path / "secrets.toml"


# --------------------------------------------------------------------------- set-password
def cmd_set_password(cfg: Config, args) -> int:
    from .web.auth import hash_password, load_secrets, save_secrets

    pw = getpass.getpass("New dashboard password (min 10 chars): ")
    if pw != getpass.getpass("Repeat password: "):
        print("Passwords do not match.")
        return 1
    try:
        h = hash_password(pw)
    except ValueError as exc:
        print(exc)
        return 1
    data = load_secrets(secrets_path(cfg))
    data["password_hash"] = h
    save_secrets(secrets_path(cfg), data)
    print(f"Password saved to {secrets_path(cfg)}. Restart the service to sign everyone out.")
    return 0


# --------------------------------------------------------------------------- v4 commands
def cmd_link_camera(cfg: Config, args) -> int:
    """Create a shared secret for a fixed camera that can call the robot to investigate."""
    import re
    from .web.auth import load_secrets, save_secrets
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", args.name):
        print("Camera name: letters, digits, _ and -, up to 32 characters.")
        return 1
    secret = pysecrets.token_urlsafe(32)
    data = load_secrets(secrets_path(cfg))
    data[f"camera_secret_{args.name}"] = secret
    save_secrets(secrets_path(cfg), data)
    print(f"Secret for camera '{args.name}' saved to {secrets_path(cfg)}.\n")
    print("1) Add to config/guardian.toml:\n")
    print(f"[[v4.cameras]]\nname = \"{args.name}\"\nplace = \"{args.place}\"\n")
    print("2) Give this secret to the camera (shown once):\n")
    print(f"   {secret}\n")
    print("3) The camera POSTs JSON to https://<robot>:8443/api/camera-alert, e.g. in Python:\n")
    print("   from guardian_drive.camera_link import sign")
    print(f"   body = json.dumps({{\"camera\": \"{args.name}\", \"kind\": \"person\"}}).encode()")
    print("   urllib.request.urlopen(urllib.request.Request(url, body, sign(SECRET, body)))")
    return 0


def cmd_puf(cfg: Config, args) -> int:
    import json as _json
    from .security import puf as P
    if args.action == "evaluate":
        print(_json.dumps(P.evaluate(), indent=2))
        return 0
    if args.action == "verify":
        import ssl
        import urllib.request
        nonce = os.urandom(32)
        ctx = ssl.create_default_context(cafile=args.cert) if args.cert else ssl.create_default_context()
        if args.cert:
            ctx.check_hostname = False  # pinned self-signed certificate
        url = f"{args.url.rstrip('/')}/api/attest?nonce={nonce.hex()}"
        with urllib.request.urlopen(url, context=ctx, timeout=10) as resp:  # nosec B310
            rep = _json.loads(resp.read())
        ok, why = P.verify_attestation(bytes.fromhex(args.public_key or rep["public_key"]), nonce, rep,
                                       args.firmware)
        if not args.public_key:
            print("WARNING: no --public-key given; trusting the key the robot sent (first use only).")
        print(f"{'OK' if ok else 'FAILED'}: {why} - device {rep.get('device_id')} firmware {rep.get('firmware', '')[:16]}")
        return 0 if ok else 1
    return 1


def ensure_password(cfg: Config) -> dict:
    """First run: create a random password and print it once (like Jupyter's token)."""
    from .web.auth import hash_password, load_secrets, save_secrets

    path = secrets_path(cfg)
    data = load_secrets(path)
    if not data.get("password_hash"):
        pw = pysecrets.token_urlsafe(12)
        data["password_hash"] = hash_password(pw)
        save_secrets(path, data)
        banner = "=" * 64
        print(f"\n{banner}\n  FIRST RUN - dashboard password: {pw}\n"
              f"  (shown once; change it with: guardian-drive set-password)\n{banner}\n", flush=True)
    return data


# --------------------------------------------------------------------------- download-model
def cmd_download_model(cfg: Config, args) -> int:
    dest = cfg.path(cfg.detector.model_path).parent
    dest.mkdir(parents=True, exist_ok=True)
    files = dict(MODEL_FILES)
    if getattr(args, "edgetpu", False):
        files["ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite"] = 5_000_000
    for name, min_size in files.items():
        target = dest / name
        if target.is_file() and target.stat().st_size >= min_size and not args.force:
            print(f"  ok  {target} (already present)")
            continue
        url = MODEL_BASE + name
        print(f"  ->  {url}")
        tmp = target.with_suffix(target.suffix + ".part")
        if not url.startswith("https://"):
            raise ValueError("model URLs must be https")
        with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as fh:  # nosec B310
            while chunk := r.read(1 << 16):
                fh.write(chunk)
        if tmp.stat().st_size < min_size:
            tmp.unlink()
            print(f"Download of {name} looks truncated - try again.")
            return 1
        tmp.replace(target)
        print(f"  ok  {target} ({target.stat().st_size // 1024} KB)")
    print("Model ready. Detector backend 'auto' will use it on next start.")
    return 0


# --------------------------------------------------------------------------- gen-cert
def _local_ips() -> list[str]:
    ips = {"127.0.0.1"}
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("192.0.2.1", 80))  # no traffic is sent; picks the LAN interface
        ips.add(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    return sorted(ips)


def generate_cert(cert_path: Path, key_path: Path, days: int = 825) -> None:
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID
    import datetime as dt

    host = socket.gethostname()
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, f"{host} (Guardian Drive)")])
    sans = [x509.DNSName("localhost"), x509.DNSName(host), x509.DNSName(f"{host}.local")]
    sans += [x509.IPAddress(ipaddress.ip_address(ip)) for ip in _local_ips()]
    now = dt.datetime.now(dt.timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - dt.timedelta(minutes=5)).not_valid_after(now + dt.timedelta(days=days))
            .add_extension(x509.SubjectAlternativeName(sans), critical=False)
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .sign(key, hashes.SHA256()))
    cert_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                           serialization.NoEncryption()))
    try:
        key_path.chmod(0o600)
    except OSError:
        pass
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    fp = cert.fingerprint(hashes.SHA256()).hex(":").upper()
    print(f"TLS certificate written to {cert_path}\n  valid for: {', '.join(str(s.value) for s in sans)}\n"
          f"  SHA-256 fingerprint: {fp}\n  (Check this fingerprint in your browser's certificate viewer on first visit.)")


def cmd_gen_cert(cfg: Config, args) -> int:
    generate_cert(cfg.path(cfg.web.tls_cert), cfg.path(cfg.web.tls_key))
    return 0


# --------------------------------------------------------------------------- setup-2fa
def cmd_setup_2fa(cfg: Config, args) -> int:
    from .web.auth import load_secrets, save_secrets
    from .web.totp import new_secret, now_code, provisioning_uri

    path = secrets_path(cfg)
    data = load_secrets(path)
    if args.disable:
        data.pop("totp_secret", None)
        save_secrets(path, data)
        print("Two-factor login disabled. Restart the service.")
        return 0
    secret = new_secret()
    uri = provisioning_uri(secret)
    print("\nScan this in your authenticator app (Google Authenticator, Authy, 1Password, Bitwarden ...):\n")
    try:
        import qrcode  # optional: pip install qrcode
        qr = qrcode.QRCode(border=1)
        qr.add_data(uri)
        qr.print_ascii(invert=True)
    except ImportError:
        print("  (pip install qrcode to show a QR code here)")
    print(f"\nOr enter this key manually: {secret}\n")
    code = input("Type the 6-digit code your app shows to confirm: ").strip()
    from .web.totp import TotpVerifier
    if not TotpVerifier(secret).verify(code):
        print(f"That code didn't match (expected something like {now_code(secret)[:2]}...). Nothing changed.")
        return 1
    data["totp_secret"] = secret
    save_secrets(path, data)
    print("Two-factor login enabled. Restart the service; every sign-in now needs a code.")
    return 0


# --------------------------------------------------------------------------- evidence
def cmd_evidence(cfg: Config, args) -> int:
    from .storage import EventStore

    store = EventStore(cfg.data_path, cfg.evidence.retention_days, cfg.evidence.encrypt)
    try:
        if args.action == "verify":
            r = store.chain.verify()
            print(f"{'OK' if r.ok else 'TAMPERING DETECTED'}: {r.problem}\n  entries: {r.entries}  files checked: "
                  f"{r.files_checked}  signing key: {r.public_key_fingerprint}"
                  + (f"\n  first bad entry: #{r.first_bad_seq}" if r.first_bad_seq else ""))
            return 0 if r.ok else 2
        if args.action == "export":
            out = Path(args.output or f"guardian-evidence-{time.strftime('%Y%m%d-%H%M%S')}.zip")
            store.chain.export(out, store)
            print(f"Evidence bundle written to {out} - verify anywhere with: python verify_evidence.py")
            return 0
        if args.action == "clip2mp4":
            from .evidence import clip_to_mp4
            src = Path(args.file)
            blob = store.vault.read(src) if src.suffix == ".enc" else src.read_bytes()
            out = clip_to_mp4(blob, Path(args.output or src.name.split(".gdclip")[0] + ".mp4"))
            print(f"Wrote {out}")
            return 0
    finally:
        store.close()
    return 1


# --------------------------------------------------------------------------- range
def cmd_range(cfg: Config, args) -> int:
    from .range.scorecard import main as scorecard_main
    rc = scorecard_main(markdown_out=args.report)
    # The lab ran two servers and the vision stack in background threads; skip interpreter
    # teardown of native libraries (seen as a segfault at exit on CI with uvloop installed).
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)


# --------------------------------------------------------------------------- train-anomaly
def cmd_train_anomaly(cfg: Config, args) -> int:
    from .security.anomaly import AnomalyModel

    m = AnomalyModel(cfg.data_path / "anomaly", cfg.anomaly.window_seconds,
                     cfg.anomaly.min_training_samples, cfg.anomaly.contamination)
    X = m.load_samples()
    print(f"{len(X)} activity windows on disk (need {cfg.anomaly.min_training_samples}).")
    if m.train(X):
        print(f"Trained. Model saved to {m.model_path}")
        return 0
    print("Not enough data yet - leave the robot watching for a while (each window is "
          f"{int(cfg.anomaly.window_seconds)} s).")
    return 1


# --------------------------------------------------------------------------- selftest
def cmd_selftest(cfg: Config, args) -> int:
    from .hardware import open_camera, open_distance, open_motors
    from .vision import build_detector

    ok = True
    real = use_real_hardware(cfg)
    print(f"Guardian Drive {__version__} | Python {sys.version.split()[0]} | Raspberry Pi: {is_raspberry_pi()} "
          f"| hardware mode: {'pi' if real else 'simulated'}")
    cam = open_camera(cfg, real)
    try:
        frame, _, _ = cam.wait_next(-1, timeout=5)
        print(f"[{'PASS' if frame is not None else 'FAIL'}] camera: {cam.name}"
              + (f" {frame.shape[1]}x{frame.shape[0]}" if frame is not None else ""))
        ok &= frame is not None
        det = build_detector(cfg, cam)
        if frame is not None:
            t = time.perf_counter()
            for _ in range(5):
                dets = det.detect(frame)
            ms = (time.perf_counter() - t) / 5 * 1000
            print(f"[PASS] detector: {det.name} - {ms:.1f} ms/frame, {len(dets)} objects in test frame")
        if det.name != "tflite":
            print("[WARN] AI model not loaded - run: guardian-drive download-model")
    finally:
        cam.stop()
    motors = open_motors(cfg, real)
    print(f"[PASS] motors: {type(motors).__name__}")
    if real and args.wiggle:
        print("       wiggling wheels for 0.3 s - keep the robot off the ground ...")
        motors.set(0.4, 0.4)
        time.sleep(0.3)
        motors.stop()
    motors.close()
    dist = open_distance(cfg, real)
    print(f"[PASS] distance sensor: {type(dist).__name__} reads {dist.read_cm():.0f} cm")
    dist.close()
    print("All checks passed." if ok else "Some checks failed.")
    return 0 if ok else 1


# --------------------------------------------------------------------------- run
def cmd_run(cfg: Config, args) -> int:
    import uvicorn

    from .pipeline import Guardian
    from .web import create_app

    if args.sim:
        cfg.system.hardware = "sim"
    hil = None
    if args.hil:
        from .hil import MockHardware
        hil = MockHardware(cfg)
        if cfg.camera.backend == "auto":
            cfg.camera.backend = "synthetic"
    if args.camera:
        cfg.camera.backend = args.camera
    if args.video:
        cfg.camera.backend, cfg.camera.device = "opencv", args.video
    if args.port:
        cfg.web.port = args.port
    if args.host:
        cfg.web.host = args.host
    insecure = args.insecure_http or cfg.web.allow_insecure_http

    secrets = ensure_password(cfg)
    ssl_kwargs = {}
    if not insecure:
        cert, key = cfg.path(cfg.web.tls_cert), cfg.path(cfg.web.tls_key)
        if not (cert.is_file() and key.is_file()):
            print("No TLS certificate found - generating a self-signed one.")
            generate_cert(cert, key)
        ssl_kwargs = {"ssl_certfile": str(cert), "ssl_keyfile": str(key)}
    else:
        log.warning("Serving over plain HTTP - passwords and video are NOT encrypted. Local testing only.")

    distance = None
    if hil is not None:
        from .hil import ECHO_TIMING_RELIABLE, HilDistance
        if not ECHO_TIMING_RELIABLE:
            log.info("HIL: emulating the distance sensor directly (OS timers too coarse for echo timing)")
            distance = HilDistance(hil)
    guardian = Guardian(cfg, secrets, real_hardware=True if hil else None, hil=hil, distance=distance).start()
    app = create_app(guardian, cfg, secrets, tls=not insecure)
    scheme = "http" if insecure else "https"
    shown = "localhost" if cfg.web.host in ("0.0.0.0", "::") else cfg.web.host  # nosec B104
    print(f"\n  Guardian Drive dashboard: {scheme}://{shown}:{cfg.web.port}"
          + "".join(f"\n                            {scheme}://{ip}:{cfg.web.port}"
                    for ip in _local_ips() if ip != "127.0.0.1") + "\n", flush=True)
    try:
        uvicorn.run(app, host=cfg.web.host, port=cfg.web.port, log_level="warning",
                    ws_max_size=4096, server_header=False, **ssl_kwargs)
    finally:
        guardian.stop()
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="guardian-drive", description="Guardian Drive - AI security robot")
    p.add_argument("--config", "-c", help="path to guardian.toml (default: config/guardian.toml)")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd")

    r = sub.add_parser("run", help="start the robot and dashboard")
    r.add_argument("--sim", action="store_true", help="force simulator (no hardware)")
    r.add_argument("--hil", action="store_true",
                   help="hardware-in-the-loop: real GPIO driver code on simulated pins (needs gpiozero)")
    r.add_argument("--camera", choices=["auto", "picamera2", "opencv", "synthetic"], help="camera backend")
    r.add_argument("--video", help="use a video file or camera index as the camera")
    r.add_argument("--host")
    r.add_argument("--port", type=int)
    r.add_argument("--insecure-http", action="store_true", help="serve plain HTTP (local testing only)")

    sub.add_parser("set-password", help="set the dashboard password")
    tf = sub.add_parser("setup-2fa", help="enable two-factor (TOTP) login")
    tf.add_argument("--disable", action="store_true")
    ev = sub.add_parser("evidence", help="verify or export the signed evidence chain")
    ev.add_argument("action", choices=["verify", "export", "clip2mp4"])
    ev.add_argument("file", nargs="?", help="clip file for clip2mp4")
    ev.add_argument("-o", "--output")
    rg = sub.add_parser("range", help="attack lab: legacy ESP8266 design vs Guardian Drive (localhost only)")
    rg.add_argument("--report", help="also write the scorecard as Markdown to this file")
    d = sub.add_parser("download-model", help="download the AI detection model")
    d.add_argument("--force", action="store_true")
    d.add_argument("--edgetpu", action="store_true", help="also fetch the Coral Edge TPU model")
    sub.add_parser("gen-cert", help="generate a self-signed TLS certificate")
    sub.add_parser("train-anomaly", help="train the anomaly model from collected data")
    lc = sub.add_parser("link-camera", help="v4: let a fixed camera call the robot to investigate")
    lc.add_argument("name")
    lc.add_argument("--place", default="front_door", help="place on the robot's map to go to")
    pf = sub.add_parser("puf", help="v4: PUF identity - evaluate the fuzzy extractor or verify a robot")
    pf.add_argument("action", choices=["evaluate", "verify"])
    pf.add_argument("--url", default="https://localhost:8443")
    pf.add_argument("--public-key", default="", help="enrolled public key (hex) to pin")
    pf.add_argument("--firmware", default=None, help="expected firmware hash")
    pf.add_argument("--cert", default=None, help="robot TLS certificate to trust")
    s = sub.add_parser("selftest", help="check hardware and model")
    s.add_argument("--wiggle", action="store_true", help="briefly spin the motors (robot off the ground!)")

    args = p.parse_args(argv)
    cfg = load_config(args.config)
    setup_logging(cfg.system.log_level)
    handlers = {
        "run": cmd_run, "set-password": cmd_set_password, "download-model": cmd_download_model,
        "gen-cert": cmd_gen_cert, "train-anomaly": cmd_train_anomaly, "selftest": cmd_selftest,
        "setup-2fa": cmd_setup_2fa, "evidence": cmd_evidence, "range": cmd_range,
        "link-camera": cmd_link_camera, "puf": cmd_puf,
    }
    if args.cmd is None:
        p.print_help()
        return 0
    return handlers[args.cmd](cfg, args)


if __name__ == "__main__":
    sys.exit(main())
