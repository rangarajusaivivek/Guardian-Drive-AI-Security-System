"""Restricted zones: polygons in normalised (0..1) image coordinates."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Zone:
    name: str
    points: list[tuple[float, float]]

    def contains(self, x: float, y: float) -> bool:
        """Ray-casting point-in-polygon test."""
        pts = self.points
        inside = False
        j = len(pts) - 1
        for i in range(len(pts)):
            xi, yi = pts[i]
            xj, yj = pts[j]
            if (yi > y) != (yj > y):
                x_cross = (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi
                if x < x_cross:
                    inside = not inside
            j = i
        return inside

    def to_dict(self) -> dict:
        return {"name": self.name, "points": [[round(x, 4), round(y, 4)] for x, y in self.points]}


def parse_zones(raw) -> list[Zone]:
    """Validate zones coming from config or the dashboard. Raises ValueError on bad input."""
    zones = []
    if not isinstance(raw, list) or len(raw) > 16:
        raise ValueError("zones must be a list of at most 16 zones")
    for z in raw:
        name = z.name if hasattr(z, "name") else z.get("name", "Zone")
        pts = z.points if hasattr(z, "points") else z.get("points", [])
        name = str(name)[:40].strip() or "Zone"
        if not isinstance(pts, list) or not 3 <= len(pts) <= 32:
            raise ValueError(f"zone {name!r} needs 3-32 points")
        clean = []
        for p in pts:
            if not isinstance(p, (list, tuple)) or len(p) != 2:
                raise ValueError(f"zone {name!r} has a malformed point")
            x, y = float(p[0]), float(p[1])
            if not (0 <= x <= 1 and 0 <= y <= 1):
                raise ValueError(f"zone {name!r} points must be within 0..1")
            clean.append((x, y))
        zones.append(Zone(name, clean))
    return zones
