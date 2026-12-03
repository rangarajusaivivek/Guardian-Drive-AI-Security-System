"""Configuration loading.

Settings come from a TOML file (config/guardian.toml) layered over the defaults
below. Secrets (password hash, alert tokens) are kept separately in
<data_dir>/secrets.toml so the main config can be committed or shared safely.
"""
from __future__ import annotations

import copy
import os
import platform
import tomllib
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any


@dataclass
class SystemConfig:
    hardware: str = "auto"
    data_dir: str = "data"
    log_level: str = "INFO"


@dataclass
class CameraConfig:
    backend: str = "auto"
    device: int = 0
    width: int = 640
    height: int = 480
    fps: int = 20
    rotate_180: bool = False


@dataclass
class DetectorConfig:
    backend: str = "auto"
    model_path: str = "models/ssd_mobilenet_v2_coco_quant_postprocess.tflite"
    labels_path: str = "models/coco_labels.txt"
    min_confidence: float = 0.5
    threads: int = 4
    watch_labels: list[str] = field(default_factory=lambda: [
        "person", "car", "motorcycle", "bicycle", "truck", "dog",
        "backpack", "handbag", "suitcase", "knife", "baseball bat",
    ])
    every_n_frames: int = 2
    accelerator: str = "cpu"   # v3: "cpu" or "edgetpu" (Coral USB Accelerator)


@dataclass
class ZoneConfig:
    name: str = "Zone"
    points: list[list[float]] = field(default_factory=list)


@dataclass
class ThreatConfig:
    quiet_start: str = "22:00"
    quiet_end: str = "06:00"
    loiter_seconds: float = 20
    alert_threshold: int = 60
    alert_cooldown_seconds: float = 60
    tamper_enabled: bool = True
    dangerous_labels: list[str] = field(default_factory=lambda: ["knife", "baseball bat"])
    zones: list[ZoneConfig] = field(default_factory=list)


@dataclass
class AnomalyConfig:
    enabled: bool = True
    window_seconds: float = 60
    min_training_samples: int = 120
    contamination: float = 0.03


@dataclass
class DriveConfig:
    max_speed: float = 0.8
    watchdog_ms: int = 500
    obstacle_stop_cm: float = 25
    left_forward: int = 17
    left_backward: int = 27
    left_enable: int = 12
    right_forward: int = 23
    right_backward: int = 24
    right_enable: int = 13
    ultrasonic_trigger: int = 5
    ultrasonic_echo: int = 6
    patrol_route: list[list[Any]] = field(default_factory=lambda: [
        ["forward", 3], ["pause", 4], ["right", 1.2], ["pause", 4],
    ])
    patrol_speed: float = 0.45


@dataclass
class WebConfig:
    # Reachable on the LAN / tailnet by design (bandit B104 reviewed).
    host: str = "0.0.0.0"  # nosec B104
    port: int = 8443
    tls_cert: str = "data/tls/cert.pem"
    tls_key: str = "data/tls/key.pem"
    allow_insecure_http: bool = False
    session_hours: float = 12
    max_login_attempts: int = 5
    lockout_minutes: float = 15
    stream_quality: int = 70


@dataclass
class CareConfig:
    """v2: fall / person-down detection for people living alone."""
    enabled: bool = True
    pose_model_path: str = "models/movenet_single_pose_lightning_ptq.tflite"
    down_seconds: float = 15
    fall_window_seconds: float = 2.0
    lying_angle: float = 55
    alert_when_disarmed: bool = True
    # v3: learned classifier (trained on real falls) + places where lying down is normal
    use_learned_model: bool = True
    fall_model_path: str = "models/fall_gbm.json"
    rest_zones: list[ZoneConfig] = field(default_factory=list)


@dataclass
class PrivacyConfig:
    """v2: privacy by design."""
    # "off" | "stream" (live view blurred unless a threat is active) | "everywhere" (also stored evidence)
    blur_people: str = "off"
    # Polygons (normalised) blacked out before anything else - never analysed, streamed or stored.
    masks: list[ZoneConfig] = field(default_factory=list)


@dataclass
class EvidenceConfig:
    """v2: signed, tamper-evident, encrypted evidence."""
    encrypt: bool = True
    clips: bool = True
    clip_seconds_before: float = 5
    clip_seconds_after: float = 5
    retention_days: int = 30


@dataclass
class PlaceConfig:
    name: str = "place"
    x: float = 0.0
    y: float = 0.0
    theta: float = 0.0


@dataclass
class AutonomyConfig:
    """v3: mapping, navigation, docking, battery and safety sensors."""
    enabled: bool = True
    map_path: str = "data/map.npz"
    places: list[PlaceConfig] = field(default_factory=list)   # empty in sim = the simulated flat's rooms
    patrol_places: list[str] = field(default_factory=lambda: ["living_room", "front_door", "hallway",
                                                              "kitchen", "bedroom"])
    max_speed: float = 0.6
    low_battery_pct: float = 20
    resume_battery_pct: float = 90
    lidar_port: str = "/dev/ttyUSB0"
    encoder_pins: list[int] = field(default_factory=list)     # [left_a, left_b, right_a, right_b]
    ticks_per_m: float = 2000.0
    cliff_front_pin: int = 0                                  # 0 = not fitted (e.g. 20)
    cliff_rear_pin: int = 0                                   # (e.g. 21)
    imu: bool = True
    battery_monitor: str = "ina219"                          # "ina219" | "none"
    i2c_bus: int = 1
    sim_drain_scale: float = 1.0


@dataclass
class AudioConfig:
    """v3: sound events (smoke/CO alarm patterns, glass break, loud noise)."""
    enabled: bool = True
    device: str = ""                                          # sounddevice input; "" = default mic
    glass_model_path: str = "models/glass_gbm.json"


@dataclass
class LinkedCamera:
    name: str = "camera"
    place: str = "front_door"     # place on the robot's map to investigate (secret: camera_secret_<name>)


@dataclass
class V4Config:
    """v4: fixed-camera investigations, GPS geofence, PUF identity."""
    cameras: list[LinkedCamera] = field(default_factory=list)
    look_seconds: float = 8.0
    gps_port: str = ""                                  # e.g. /dev/serial0 (u-blox NEO-6M/M8N)
    geofence: list[list[float]] = field(default_factory=list)   # [[lat, lon], ...]
    geofence_buffer_m: float = 5.0
    puf: str = "off"                                    # off | emulated | sram_dump
    puf_helper_path: str = "data/puf_helper.json"


@dataclass
class AlertConfig:
    ntfy_url: str = ""
    webhook_url: str = ""
    attach_snapshot: bool = True
    # v3 backup channels when the internet is down (secrets: lora_secret in data/secrets.toml)
    sms_port: str = ""
    sms_numbers: list[str] = field(default_factory=list)
    lora_port: str = ""
    lora_address: int = 0


@dataclass
class Config:
    system: SystemConfig = field(default_factory=SystemConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    threats: ThreatConfig = field(default_factory=ThreatConfig)
    anomaly: AnomalyConfig = field(default_factory=AnomalyConfig)
    drive: DriveConfig = field(default_factory=DriveConfig)
    web: WebConfig = field(default_factory=WebConfig)
    alerts: AlertConfig = field(default_factory=AlertConfig)
    care: CareConfig = field(default_factory=CareConfig)
    privacy: PrivacyConfig = field(default_factory=PrivacyConfig)
    evidence: EvidenceConfig = field(default_factory=EvidenceConfig)
    autonomy: AutonomyConfig = field(default_factory=AutonomyConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    v4: V4Config = field(default_factory=V4Config)
    # Directory the config file was loaded from; relative paths resolve against it.
    base_dir: Path = field(default_factory=Path.cwd)

    def path(self, value: str) -> Path:
        """Resolve a (possibly relative) path from the config against base_dir."""
        p = Path(value).expanduser()
        return p if p.is_absolute() else (self.base_dir / p)

    @property
    def data_path(self) -> Path:
        p = self.path(self.system.data_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p


def _build(cls, data: dict[str, Any]):
    """Build a dataclass from a dict, ignoring unknown keys and recursing."""
    obj = cls()
    for f in fields(cls):
        if f.name not in data:
            continue
        value = data[f.name]
        current = getattr(obj, f.name)
        if is_dataclass(current) and isinstance(value, dict):
            value = _build(type(current), value)
        elif f.name in ("zones", "masks", "rest_zones") and isinstance(value, list):
            value = [_build(ZoneConfig, z) for z in value if isinstance(z, dict)]
        elif f.name == "cameras" and isinstance(value, list):
            value = [_build(LinkedCamera, z) for z in value if isinstance(z, dict)]
        elif f.name == "places" and isinstance(value, list):
            value = [_build(PlaceConfig, z) for z in value if isinstance(z, dict)]
        setattr(obj, f.name, value)
    return obj


def load_config(path: str | os.PathLike | None = None) -> Config:
    """Load config from `path`, $GUARDIAN_CONFIG, or config/guardian.toml.

    A missing file is not an error: defaults are used (handy for a first run).
    """
    candidates = [path, os.environ.get("GUARDIAN_CONFIG"), "config/guardian.toml"]
    for c in candidates:
        if c and Path(c).is_file():
            cfg_path = Path(c).resolve()
            with open(cfg_path, "rb") as fh:
                raw = tomllib.load(fh)
            cfg = _build(Config, raw)
            # Project root = parent of the config/ directory.
            cfg.base_dir = cfg_path.parent.parent if cfg_path.parent.name == "config" else cfg_path.parent
            return cfg
    return Config()


def is_raspberry_pi() -> bool:
    try:
        model = Path("/proc/device-tree/model").read_text(errors="ignore")
        return "Raspberry Pi" in model
    except OSError:
        return platform.machine() in ("armv7l",) and Path("/dev/gpiomem").exists()


def use_real_hardware(cfg: Config) -> bool:
    mode = cfg.system.hardware.lower()
    if mode == "pi":
        return True
    if mode == "sim":
        return False
    return is_raspberry_pi()


def config_copy(cfg: Config) -> Config:
    return copy.deepcopy(cfg)
