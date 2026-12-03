"""v4: GPS (NMEA 0183) and geofencing - outdoor patrol and theft tracking.

* `parse_nmea` checks the XOR checksum and decodes $..GGA (fix, satellites, HDOP, altitude) and
  $..RMC (position, speed, course, validity) from any talker (GP, GN, GL, GA).
* `Geofence` is a polygon (lat/lon) with a haversine buffer; `GeofenceMonitor` turns position
  updates into events: left the fence, back inside, moving while the robot was picked up (theft).
* `SerialGps` reads a u-blox NEO-6M/M8N style module on a UART; `SimGps` replays a track.
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass

EARTH_R = 6371008.8


def nmea_checksum_ok(line: str) -> bool:
    line = line.strip()
    if not line.startswith("$") or "*" not in line:
        return False
    body, _, cs = line[1:].partition("*")
    calc = 0
    for ch in body:
        calc ^= ord(ch)
    try:
        return calc == int(cs[:2], 16)
    except ValueError:
        return False


def _coord(value: str, hemi: str) -> float | None:
    if not value:
        return None
    dot = value.index(".")
    deg = float(value[:dot - 2])
    minutes = float(value[dot - 2:])
    v = deg + minutes / 60.0
    return -v if hemi in ("S", "W") else v


@dataclass
class Fix:
    lat: float
    lon: float
    valid: bool = True
    sats: int = 0
    hdop: float = 99.0
    alt_m: float = 0.0
    speed_mps: float = 0.0
    course_deg: float = 0.0
    ts: float = 0.0


def parse_nmea(line: str, fix: Fix | None = None) -> Fix | None:
    """Update/return a Fix from one sentence; None for invalid or unsupported sentences."""
    if not nmea_checksum_ok(line):
        return None
    f = line.strip()[1:].split("*")[0].split(",")
    kind = f[0][2:]
    fix = fix or Fix(0.0, 0.0, False)
    try:
        if kind == "GGA" and len(f) >= 10:
            q = int(f[6] or 0)
            lat, lon = _coord(f[2], f[3]), _coord(f[4], f[5])
            fix.valid = q > 0 and lat is not None
            if fix.valid:
                fix.lat, fix.lon = lat, lon
            fix.sats = int(f[7] or 0)
            fix.hdop = float(f[8] or 99)
            fix.alt_m = float(f[9] or 0)
        elif kind == "RMC" and len(f) >= 9:
            fix.valid = f[2] == "A"
            lat, lon = _coord(f[3], f[4]), _coord(f[5], f[6])
            if fix.valid and lat is not None:
                fix.lat, fix.lon = lat, lon
            fix.speed_mps = float(f[7] or 0) * 0.514444
            fix.course_deg = float(f[8] or 0)
        else:
            return None
    except (ValueError, IndexError):
        return None
    fix.ts = time.time()
    return fix


def haversine(a: tuple[float, float], b: tuple[float, float]) -> float:
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * EARTH_R * math.asin(math.sqrt(h))


class Geofence:
    """Polygon of (lat, lon) vertices, plus `buffer_m` of tolerance for GPS error."""

    def __init__(self, polygon: list[tuple[float, float]], buffer_m: float = 5.0) -> None:
        if len(polygon) < 3:
            raise ValueError("a geofence needs at least 3 points")
        self.poly = polygon
        self.buffer_m = buffer_m
        self.lat0 = sum(p[0] for p in polygon) / len(polygon)
        self._xy = [self._local(p) for p in polygon]

    def _local(self, p):  # equirectangular projection around the fence - fine for < ~10 km
        return (math.radians(p[1]) * EARTH_R * math.cos(math.radians(self.lat0)), math.radians(p[0]) * EARTH_R)

    def distance_outside(self, lat: float, lon: float) -> float:
        """0 if inside the polygon, else metres to its nearest edge."""
        x, y = self._local((lat, lon))
        inside = False
        pts = self._xy
        for i in range(len(pts)):
            (x1, y1), (x2, y2) = pts[i], pts[(i + 1) % len(pts)]
            if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
                inside = not inside
        if inside:
            return 0.0
        best = float("inf")
        for i in range(len(pts)):
            (x1, y1), (x2, y2) = pts[i], pts[(i + 1) % len(pts)]
            dx, dy = x2 - x1, y2 - y1
            t = max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / (dx * dx + dy * dy or 1)))
            best = min(best, math.hypot(x - (x1 + t * dx), y - (y1 + t * dy)))
        return best

    def contains(self, lat: float, lon: float) -> bool:
        return self.distance_outside(lat, lon) <= self.buffer_m


class GeofenceMonitor:
    """Feeds fixes; emits ("geofence_exit"|"geofence_return"|"robot_moving_while_lifted", detail)."""

    def __init__(self, fence: Geofence, on_event, lifted=lambda: False, min_sats: int = 4,
                 max_hdop: float = 5.0, confirm: int = 3) -> None:
        self.fence, self.on_event, self.lifted = fence, on_event, lifted
        self.min_sats, self.max_hdop, self.confirm = min_sats, max_hdop, confirm
        self.outside = False
        self._streak = 0
        self.last: Fix | None = None
        self._lift_origin = None

    def update(self, fix: Fix) -> None:
        if not fix.valid or fix.sats < self.min_sats or fix.hdop > self.max_hdop:
            return  # don't alarm on a poor fix
        self.last = fix
        out = not self.fence.contains(fix.lat, fix.lon)
        self._streak = self._streak + 1 if out != self.outside else 0
        if self._streak >= self.confirm:  # debounce GPS jitter at the boundary
            self.outside, self._streak = out, 0
            d = self.fence.distance_outside(fix.lat, fix.lon)
            self.on_event("geofence_exit" if out else "geofence_return",
                          f"{fix.lat:.6f},{fix.lon:.6f} ({d:.0f} m outside)" if out else
                          f"{fix.lat:.6f},{fix.lon:.6f}")
        if self.lifted():
            if self._lift_origin is None:
                self._lift_origin = (fix.lat, fix.lon)
            elif haversine(self._lift_origin, (fix.lat, fix.lon)) > 25:
                self.on_event("robot_moving_while_lifted",
                              f"carried {haversine(self._lift_origin, (fix.lat, fix.lon)):.0f} m - now at "
                              f"{fix.lat:.6f},{fix.lon:.6f}")
                self._lift_origin = (fix.lat, fix.lon)
        else:
            self._lift_origin = None


def nmea_sentence(body: str) -> str:
    cs = 0
    for ch in body:
        cs ^= ord(ch)
    return f"${body}*{cs:02X}"


def make_gga(lat: float, lon: float, sats: int = 9, hdop: float = 0.9) -> str:
    def dm(v, deg_digits):
        a = abs(v)
        d = int(a)
        return f"{d:0{deg_digits}d}{(a - d) * 60:07.4f}"
    t = time.strftime("%H%M%S", time.gmtime())
    return nmea_sentence(f"GPGGA,{t}.00,{dm(lat, 2)},{'N' if lat >= 0 else 'S'},{dm(lon, 3)},"
                         f"{'E' if lon >= 0 else 'W'},1,{sats:02d},{hdop:.1f},250.0,M,-33.0,M,,")


class SerialGps:
    def __init__(self, port: str = "/dev/serial0", baud: int = 9600) -> None:
        import serial  # type: ignore
        self.ser = serial.Serial(port, baud, timeout=1)
        self.fix = Fix(0.0, 0.0, False)
        self.listeners: list = []
        self._running = False

    def start(self) -> "SerialGps":
        self._running = True

        def loop():
            while self._running:
                line = self.ser.readline().decode("ascii", "replace")
                f = parse_nmea(line, self.fix)
                if f is not None and line[3:6] == "GGA":
                    for fn in self.listeners:
                        fn(f)
        threading.Thread(target=loop, name="gps", daemon=True).start()
        return self

    def stop(self) -> None:
        self._running = False
