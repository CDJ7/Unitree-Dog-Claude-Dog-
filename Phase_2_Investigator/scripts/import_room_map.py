#!/usr/bin/env python3
"""Turn a known LiDAR map (a ROS map: .yaml + .pgm) plus drawn zone polygons into a Phase 2 zone map.

    python scripts/import_room_map.py                                   # Room 101 -> outputs/zone_map/room101
    python scripts/import_room_map.py --zones real_robot/room101/zones.yaml --out outputs/zone_map/room101

Room 101 already has a good map (APEx-2.0: CAD walls + TurtleBot SLAM, 96 % of the floor seen), so the
dog doesn't need to build one: it relocalises on this map (scan matching, with the start hint from the
zones file) and drives to the zones drawn on it. The output folder works with goto_zone.py like a map
from map_zones.py: map.npz (occupancy + fixed zones), zones.json (zones, goal points, start hint),
zone_map.png (check this picture: the coloured zones should sit where you drew them).
Nothing here talks to the dog.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import yaml  # noqa: E402


def load_ros_map(yaml_path):
    """OccupancyGrid from a ROS map_server map (trinary PGM: 0 occupied, 254 free, 205 unknown)."""
    from PIL import Image
    from navigation.occupancy import OccupancyGrid
    m = yaml.safe_load(Path(yaml_path).read_text())
    img = np.array(Image.open(Path(yaml_path).parent / m["image"]).convert("L"))[::-1]   # row 0 = lowest y
    if m.get("negate", 0):
        img = 255 - img
    occ_p = (255 - img.astype(float)) / 255.0
    res = float(m["resolution"])
    g = OccupancyGrid(origin=m["origin"][:2], size=(img.shape[1] * res, img.shape[0] * res), res=res)
    assert g.shape == img.shape, (g.shape, img.shape)
    occ, free = occ_p > m["occupied_thresh"], occ_p < m["free_thresh"]
    if m.get("mode", "trinary") == "trinary":
        free &= img != 205                    # 205 is the trinary "unknown" value (its brightness looks free)
    g.logodds[occ], g.logodds[free] = 2.0, -2.0
    g.seen[:] = occ | free
    return g


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zones", default=str(ROOT / "real_robot/room101/zones.yaml"))
    ap.add_argument("--config", default=str(ROOT / "real_robot/room_zones.yaml"), help="zone names (classes)")
    ap.add_argument("--out", default=str(ROOT / "outputs/zone_map/room101"))
    a = ap.parse_args()
    from mapping.zone_map import ZoneMap
    zf = Path(a.zones)
    z = yaml.safe_load(zf.read_text())
    classes = yaml.safe_load(Path(a.config).read_text())["classes"]
    missing = [n for n in z["zones"] if n not in classes]
    if missing:
        raise SystemExit(f"zones {missing} in {zf} are not in classes {classes} of {a.config}: rename them in both")
    g = load_ros_map(zf.parent / z["map"])
    zm = ZoneMap(g, classes)
    zm.set_polygons(z["zones"])
    out = Path(a.out)
    extra = {"backend": "imported", "source_map": str((zf.parent / z["map"]).resolve().relative_to(ROOT)),
             "zones_file": str(zf.resolve().relative_to(ROOT)), "start_hint": z.get("start"), "model": None}
    zm.save(out, extra=extra)
    regions = zm.regions()
    print(f"map {g.shape[1]} x {g.shape[0]} cells of {g.res} m, free {g.free().sum() * g.res ** 2:.0f} m2")
    for n in classes:
        r = regions.get(n)
        print(f"  {n:10s} " + (f"{r['area_m2']:5.1f} m2 free, goal {r['goal']}" if r else "NOT ON THE MAP"))
    if z.get("start"):
        s = z["start"]
        r, c = g.to_cell((s["x"], s["y"]))
        print(f"start hint ({s['x']}, {s['y']}, {s['yaw_deg']} deg): "
              f"{'free floor' if g.free()[r, c] else 'NOT FREE on the map: move it'}")
    print(f"-> {out} (check zone_map.png)")


if __name__ == "__main__":
    main()
