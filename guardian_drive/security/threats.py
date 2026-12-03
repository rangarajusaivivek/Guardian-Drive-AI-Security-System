"""Threat engine: turns detections, tracks, tamper state and anomaly scores
into scored threats (0-100) and alerts.

Signals and base scores
-----------------------
  person            person present while armed                        30
  vehicle           car/truck/motorcycle present                      20
  motion            unclassified motion (no AI model installed)       15
  zone_intrusion    person's feet inside a restricted zone            60
  loitering         same person present > loiter_seconds              60-90
  dangerous_object  possible knife / bat near a person                75
  camera_tamper     lens covered, blinded or blurred                  70
  activity_anomaly  Isolation Forest flags the last activity window   40-70
  fall_detected     upright -> lying fast (care mode, v2)              80
  person_down       person lying for care.down_seconds (care mode)     90
  smoke_alarm       T3 smoke-alarm pattern heard (v3)                  90  (always alerts)
  co_alarm          T4 carbon-monoxide pattern heard (v3)              95  (always alerts)
  robot_lifted      IMU: robot picked up - possible theft (v3)         85  (always alerts)
  robot_tipped      IMU: robot fell over (v3)                          65  (always alerts)
  glass_break       glass-break classifier (v3)                        75
  loud_noise        sudden loud sound (v3)                             40
  battery_low       battery low / docking failed (v3)                  45
  intruder_confirmed robot investigated a camera alert and saw a person (v4) 95
  geofence_exit     GPS left the geofence (v4)                         70  (always alerts)
  robot_moving_while_lifted  carried away - GPS track attached (v4)    95  (always alerts)

Context multipliers: activity during quiet hours (default 22:00-06:00) adds
+25 to person/zone/loiter/vehicle/motion threats. The *threat level* shown on
the dashboard is the highest recent threat score, decaying over ~30 s.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, time as dtime

from ..vision.detector import Detection
from ..vision.tamper import TamperState
from ..vision.tracker import Track
from .anomaly import AnomalyResult
from .zones import Zone

VEHICLES = {"car", "truck", "motorcycle", "bus", "bicycle"}

SEVERITY = [(80, "critical"), (60, "high"), (35, "medium"), (0, "low")]


def severity(score: float) -> str:
    for threshold, name in SEVERITY:
        if score >= threshold:
            return name
    return "low"


@dataclass
class Threat:
    kind: str
    score: int
    message: str
    label: str = ""
    track_id: int | None = None
    zone: str = ""
    box: tuple[float, float, float, float] | None = None
    ts: float = field(default_factory=time.time)
    alert: bool = False

    @property
    def severity(self) -> str:
        return severity(self.score)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["severity"] = self.severity
        return d


def _parse_hhmm(s: str) -> dtime:
    h, m = s.strip().split(":")
    return dtime(int(h), int(m))


def in_quiet_hours(now: float, start: str, end: str) -> bool:
    t = datetime.fromtimestamp(now).time()
    a, b = _parse_hhmm(start), _parse_hhmm(end)
    return (a <= t < b) if a <= b else (t >= a or t < b)


class ThreatEngine:
    CARE_KINDS = ("fall_detected", "person_down")
    ALWAYS_KINDS = ("camera_tamper", "smoke_alarm", "co_alarm", "robot_lifted", "robot_tipped",
                    "geofence_exit", "robot_moving_while_lifted")

    def __init__(self, cfg, zones: list[Zone], care=None) -> None:
        self.cfg = cfg
        self.care = care
        self.zones = zones
        self._cooldowns: dict[tuple, float] = {}
        self._level = 0.0
        self._level_ts = time.time()
        self.active: list[Threat] = []
        self.dangerous = set(cfg.dangerous_labels)

    def set_zones(self, zones: list[Zone]) -> None:
        self.zones = zones

    # ---------------------------------------------------------------------
    def level(self, now: float | None = None) -> float:
        """Current threat level 0-100 with exponential decay (half-life ~10 s)."""
        now = time.time() if now is None else now
        # max(0, ...) guards against the clock jumping backwards (a Pi has no RTC;
        # NTP can move time by years at boot).
        return self._level * 0.5 ** (max(0.0, now - self._level_ts) / 10.0)

    def _raise_level(self, score: float, now: float) -> None:
        cur = self.level(now)
        self._level, self._level_ts = max(cur, score), now

    def _cooldown_ok(self, key: tuple, now: float) -> bool:
        last = self._cooldowns.get(key, 0.0)
        if now - last >= self.cfg.alert_cooldown_seconds:
            self._cooldowns[key] = now
            return True
        return False

    # ---------------------------------------------------------------------
    def evaluate(self, detections: list[Detection], tracks: list[Track],
                 tamper: TamperState | None = None, anomaly: AnomalyResult | None = None,
                 armed: bool = True, now: float | None = None, postures: dict | None = None,
                 system: list[Threat] | None = None) -> list[Threat]:
        """Score the current frame. Returns all threats; those with `alert=True` should notify."""
        now = time.time() if now is None else now
        quiet = in_quiet_hours(now, self.cfg.quiet_start, self.cfg.quiet_end)
        bonus = 25 if quiet else 0
        threats: list[Threat] = []
        track_by_id = {t.id: t for t in tracks}

        if system:
            threats.extend(system)  # sound, IMU and battery events from the pipeline
        if tamper is not None and tamper.tampered and self.cfg.tamper_enabled:
            threats.append(Threat("camera_tamper", 70,
                                  f"Camera {tamper.reason} - possible tampering", ts=now))

        if anomaly is not None and anomaly.anomalous and anomaly.trained:
            s = int(min(70, 40 + anomaly.score * 150))
            threats.append(Threat("activity_anomaly", s,
                                  "Unusual activity pattern for this time of day (ML anomaly model)", ts=now))

        if postures and self.care is not None and self.care.enabled:
            det_by_track = {d.track_id: d for d in detections if d.track_id is not None}
            for tid, st in postures.items():
                if not st.lying or getattr(st, "in_rest_zone", False):
                    continue
                vanished_after_fall = st.fell_at is not None and not getattr(st, "visible", True)
                if tid not in track_by_id and not vanished_after_fall:
                    continue  # no "ghost" alerts for people who simply left the view
                det = det_by_track.get(tid)
                box = det.box if det else None
                down = st.down_for(now)
                if down >= self.care.down_seconds:
                    msg = (f"Person #{tid} fell and has not been seen getting up for {int(down)} s - may need help"
                           if vanished_after_fall else
                           f"Person #{tid} has been on the floor for {int(down)} s - may need help")
                    threats.append(Threat("person_down", 90, msg, "person", tid, "", box, now))
                elif st.fell_at is not None and not st.fall_alerted:
                    threats.append(Threat("fall_detected", 80, f"Possible fall: person #{tid} went down suddenly",
                                          "person", tid, "", box, now))

        people = [d for d in detections if d.label == "person" and d.track_id in track_by_id]
        for det in detections:
            tr = track_by_id.get(det.track_id)
            if tr is None:
                continue  # unconfirmed track - avoid alerting on single-frame noise
            if det.label == "person":
                hit_zones = [z.name for z in self.zones if z.contains(*det.foot)]
                tr.zones.update(hit_zones)
                if hit_zones:
                    threats.append(Threat("zone_intrusion", min(100, 60 + bonus),
                                          f"Person #{tr.id} entered restricted zone '{hit_zones[0]}'",
                                          "person", tr.id, hit_zones[0], det.box, now))
                down = bool(postures and postures.get(tr.id) is not None and postures[tr.id].lying)
                if tr.age >= self.cfg.loiter_seconds and not down:  # someone on the floor isn't "loitering"
                    extra = min(30, int((tr.age - self.cfg.loiter_seconds) / 2))
                    threats.append(Threat("loitering", min(100, 60 + extra + bonus),
                                          f"Person #{tr.id} loitering for {int(tr.age)} s",
                                          "person", tr.id, "", det.box, now))
                threats.append(Threat("person", min(100, 30 + bonus),
                                      f"Person #{tr.id} detected", "person", tr.id, "", det.box, now))
            elif det.label in self.dangerous and det.score >= 0.6 and people:
                threats.append(Threat("dangerous_object", 75,
                                      f"Possible {det.label} detected near a person (verify visually)",
                                      det.label, tr.id, "", det.box, now))
            elif det.label in VEHICLES:
                threats.append(Threat("vehicle", min(100, 20 + bonus),
                                      f"{det.label.title()} #{tr.id} detected", det.label, tr.id, "", det.box, now))
            elif det.label == "motion":
                threats.append(Threat("motion", min(100, 15 + bonus),
                                      "Motion detected", "motion", tr.id, "", det.box, now))

        if not armed:
            # Disarmed: still show what is seen, but never alert or raise the level
            # (tamper is the exception - it matters even when disarmed).
            care_alerts = self.care is not None and self.care.alert_when_disarmed
            for t in threats:
                if t.kind in self.ALWAYS_KINDS or (care_alerts and t.kind in self.CARE_KINDS):
                    self._finalize(t, now)
                    if t.kind == "fall_detected" and t.alert and postures and t.track_id in postures:
                        postures[t.track_id].fall_alerted = True
            self.active = threats
            return threats

        for t in threats:
            self._finalize(t, now)
            if t.kind == "fall_detected" and t.alert and postures and t.track_id in postures:
                postures[t.track_id].fall_alerted = True  # once per fall; person_down takes over
        self.active = threats
        return threats

    def _finalize(self, t: Threat, now: float) -> None:
        self._raise_level(t.score, now)
        if t.score >= self.cfg.alert_threshold:
            # Zone alerts cool down per zone (one alert per intrusion episode, even if the
            # tracker re-identifies the person); loitering per person; others per type.
            if t.kind == "zone_intrusion":
                key = (t.kind, t.zone)
            elif t.kind in ("loitering", "fall_detected", "person_down"):
                key = (t.kind, t.track_id)
            else:
                key = (t.kind, None)
            t.alert = self._cooldown_ok(key, now)
