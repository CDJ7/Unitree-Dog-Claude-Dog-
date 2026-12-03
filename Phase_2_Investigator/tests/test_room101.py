"""Room 101: the imported APEx map with drawn zones, relocalisation with a start hint, reachable zone goals."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="module")
def room(tmp_path_factory):
    import yaml
    from mapping.zone_map import ZoneMap
    from scripts.import_room_map import load_ros_map
    z = yaml.safe_load((ROOT / "real_robot/room101/zones.yaml").read_text())
    classes = yaml.safe_load((ROOT / "real_robot/room_zones.yaml").read_text())["classes"]
    g = load_ros_map(ROOT / "real_robot/room101" / z["map"])
    zm = ZoneMap(g, classes)
    zm.set_polygons(z["zones"])
    out = tmp_path_factory.mktemp("room101")
    zm.save(out, extra={"start_hint": z["start"]})
    return ZoneMap.load(out)[0], z


def scan(g, x, y, n=360, rmax=8.0):
    """Ideal LiDAR hits from (x, y) on the map's occupied cells."""
    occ, pts = g.occupied(), []
    for a in np.linspace(0, 2 * np.pi, n, endpoint=False):
        for r in np.arange(0.3, rmax, 0.025):
            p = np.array([x + r * np.cos(a), y + r * np.sin(a)])
            rr, cc = g.to_cell(p)
            if not g.inside(rr, cc):
                break
            if occ[rr, cc]:
                pts.append(p)
                break
    return np.array(pts)


def test_map_and_zones(room):
    zm, z = room
    g = zm.grid
    assert abs(g.free().sum() * g.res ** 2 - 160.8) < 1.0           # 254-pixels of room101_merged.pgm; 205 = unknown
    regions = zm.regions()
    assert set(regions) == set(zm.classes) == set(z["zones"])
    s = z["start"]
    assert g.free()[g.to_cell((s["x"], s["y"]))]
    assert zm.zone_at((s["x"], s["y"]))[0] == zm.classes.index("zone_2")   # the start spot is in the blue zone


def test_goals_reachable_from_start(room):
    from navigation.planner import CostField
    zm, z = room
    g = zm.grid
    f = CostField(g, g.costmap(robot_radius=0.32), (z["start"]["x"], z["start"]["y"]))
    for name, r in zm.regions().items():
        assert f.path_to(g.to_cell(r["goal"])) is not None, name
        assert zm.zone_at(r["goal"])[0] == zm.classes.index(name)


def test_relocalise_with_hint(room):
    from mapping.localize import _rot, align
    zm, z = room
    s = z["start"]
    hint = (s["x"], s["y"], np.radians(s["yaw_deg"]), s["radius_m"], np.radians(s["max_dyaw_deg"]))
    rng = np.random.default_rng(0)
    for x, y, yaw, at_start in [(18.0, 2.31, np.radians(175), True), (17.6, 2.6, np.radians(160), True),
                                (5.0, 2.5, 0.3, False)]:
        pts = scan(zm.grid, x, y)
        odom = _rot(pts - [x, y], -yaw) + rng.normal(0, 0.02, pts.shape)     # the dog's frame after a reboot
        r = align(zm.grid, odom, (0, 0), 0.0, hint=hint)
        if at_start:
            assert r["ok"] and np.hypot(r["x"] - x, r["y"] - y) < 0.1
            assert abs((r["yaw"] - yaw + np.pi) % (2 * np.pi) - np.pi) < np.radians(3)
        else:                                                                   # not at the start spot: refuse
            assert not r["ok"] and "start spot" in r["why"]
