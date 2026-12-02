"""Map of points of interest (POIs) for a detective: blood-like stains and detected objects, in world/map
coordinates, merged over repeated sightings.

Sources fill it the same way:
  * live: camera detections (stain blobs, YOLO objects) placed in the world with depth (sim) or LiDAR (real Go2);
  * ground truth (sim only): the scenario's stain clusters, to test the crime-path reasoning on its own.

No bloodstain-pattern analysis is needed: a stain POI only says "red/dark mark here, this big, on this surface".
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field

import numpy as np

SURFACES = ("wall", "floor", "furniture", "unknown")


@dataclass
class POI:
    id: str
    kind: str                       # "stain" | "object"
    label: str                      # "stain", or the object class ("knife", "baseball bat", ...)
    xyz: np.ndarray                 # world / map frame, m
    surface: str = "unknown"        # wall | floor | furniture | unknown (stains)
    normal: np.ndarray | None = None    # surface normal (stains on walls), unit, pointing into the room
    size: float = 1.0               # stains: amount of staining (stain count, or area in cm^2 from a camera)
    conf: float = 1.0
    n_obs: int = 1                  # sightings merged into this POI
    source: str = "camera"          # camera | ground_truth
    notes: str = ""

    @property
    def xy(self):
        return np.asarray(self.xyz[:2], float)

    def to_dict(self):
        d = asdict(self)
        d["xyz"] = [round(float(v), 3) for v in self.xyz]
        d["normal"] = None if self.normal is None else [round(float(v), 3) for v in self.normal]
        return d


@dataclass
class POIMap:
    merge_radius_stain: float = 0.30    # sightings closer than this (same surface) are one stain POI
    merge_radius_object: float = 0.50   # same label closer than this is one object
    pois: list = field(default_factory=list)
    _next: int = 0

    def add(self, kind, label, xyz, surface="unknown", normal=None, size=1.0, conf=1.0, source="camera"):
        """Add one sighting; merges into an existing POI when close enough. Returns the POI."""
        xyz = np.asarray(xyz, float)
        r = self.merge_radius_stain if kind == "stain" else self.merge_radius_object
        best, best_d = None, r
        for p in self.pois:
            if p.kind != kind or (kind == "object" and p.label != label) or (kind == "stain" and p.surface != surface):
                continue
            d = float(np.linalg.norm(p.xyz - xyz))
            if d <= best_d:
                best, best_d = p, d
        if best is None:
            p = POI(f"{'S' if kind == 'stain' else 'O'}{self._next}", kind, label, xyz, surface,
                    None if normal is None else np.asarray(normal, float), float(size), float(conf), 1, source)
            self._next += 1
            self.pois.append(p)
            return p
        n = best.n_obs                                        # running average of position / normal
        best.xyz = (best.xyz * n + xyz) / (n + 1)
        if normal is not None:
            nv = np.asarray(normal, float) if best.normal is None else best.normal * n + np.asarray(normal, float)
            best.normal = nv / max(np.linalg.norm(nv), 1e-9)
        best.size = max(best.size, float(size))               # the best (closest, clearest) view of it
        best.conf = max(best.conf, float(conf))
        best.n_obs = n + 1
        return best

    def stains(self, surface=None):
        return [p for p in self.pois if p.kind == "stain" and (surface is None or p.surface == surface)]

    def objects(self):
        return [p for p in self.pois if p.kind == "object"]

    def save(self, path):
        with open(path, "w") as f:
            json.dump({"pois": [p.to_dict() for p in self.pois]}, f, indent=1)

    @classmethod
    def load(cls, path):
        m = cls()
        for d in json.load(open(path))["pois"]:
            d["xyz"] = np.asarray(d["xyz"], float)
            d["normal"] = None if d["normal"] is None else np.asarray(d["normal"], float)
            m.pois.append(POI(**d))
        m._next = len(m.pois)
        return m

    @classmethod
    def from_ground_truth(cls, gt):
        """Sim only: one stain POI per ground-truth stain cluster (what a perfect detector would report)."""
        m = cls()
        for c in gt["clusters"]:
            normal = np.asarray(c["normal"], float) if c.get("normal") is not None else None
            m.pois.append(POI(f"S{m._next}", "stain", "stain", np.asarray(c["center"], float),
                              c["surface_kind"] if c["surface_kind"] in SURFACES else "unknown", normal,
                              float(c["n_stains"]), 1.0, 1, "ground_truth", c["id"]))
            m._next += 1
        return m


def dist_xy(a, b):
    return float(math.hypot(a[0] - b[0], a[1] - b[1]))
