"""Multi-room simulator buildings, red-vinyl marks in the scenarios, the 3-D LiDAR map."""
import json

import numpy as np
import pytest

import sim_env  # noqa: F401
from sim_env.buildings import BUILDINGS, _walls, room_of, scene_xml


def test_walls_leave_door_gaps_and_close_corners():
    boxes = _walls([((0, 0), (4, 0), [(2.0, 1.0)])])
    assert len(boxes) == 2                                    # one door -> two pieces
    (c0, _, s0, _), (c1, _, s1, _) = boxes
    assert c0 + s0 == pytest.approx(1.5 + 0.05) and c1 - s1 == pytest.approx(2.5 - 0.05)


def test_every_room_is_reachable_through_doors():
    """Flood-fill the free floor of each building (robot footprint ~0.6 m wide): every room's centre region is
    connected to the spawn."""
    from scipy.ndimage import binary_erosion, label
    res = 0.05
    for bid, b in BUILDINGS.items():
        W, H = b["size"]
        xs, ys = np.arange(0, W, res) + res / 2, np.arange(0, H, res) + res / 2
        X, Y = np.meshgrid(xs, ys)
        free = np.ones(X.shape, bool)
        for cx, cy, sx, sy in _walls(b["walls"]):
            free &= ~((np.abs(X - cx) <= sx) & (np.abs(Y - cy) <= sy))
        for _, (cx, cy, _), (sx, sy, _), _ in b["furniture"]:
            free &= ~((np.abs(X - cx) <= sx / 2) & (np.abs(Y - cy) <= sy / 2))
        free = binary_erosion(free, iterations=6)               # 0.3 m half-width
        lab, _ = label(free)
        sx_, sy_, _ = b["spawn"]
        home = lab[int(sy_ / res), int(sx_ / res)]
        assert home > 0, bid
        for room, (x0, y0, x1, y1) in b["rooms"].items():
            m = (X > x0) & (X < x1) & (Y > y0) & (Y < y1)
            assert (lab[m] == home).any(), f"{bid}: {room} unreachable"


def test_scene_xml_loads_in_mujoco():
    import mujoco
    for bid, b in BUILDINGS.items():
        m = mujoco.MjModel.from_xml_string(scene_xml(bid, b))
        assert m.ngeom > 20
    assert room_of("csi_office", (5.0, 4.0)) == "corridor"


def test_scenario_marks_become_ground_truth_targets():
    from sim_env.scenario_scene import load_scenario_config, mark_clusters, marks_xml, resolve_marks
    for n in (6, 7, 8):
        scn = load_scenario_config(n)
        marks = resolve_marks(scn)
        assert len(marks) >= 7 and {m["surface"] for m in marks} == {"floor", "wall"}
        assert {m["room"] for m in marks} == set(BUILDINGS[scn["environment"]]["rooms"]) - {"corridor"} or n == 7
        cl = mark_clusters(marks)
        assert all(c["mechanisms"] == ["tape"] and len(c["center"]) == 3 for c in cl)
        w = [m for m in marks if m["surface"] == "wall"][0]
        assert abs(np.dot(w["normal"], [0, 0, 1])) < 1e-9 and w["center"][2] > 0.1
        assert marks_xml(marks).count("<geom") == len(marks)


def test_lidar_map_voxelizes_and_writes_a_ply(tmp_path):
    from analysis.lidar_map import LidarMap3D
    lm = LidarMap3D(voxel=0.05)
    wall = np.stack(np.meshgrid(np.linspace(0, 2, 81), [1.0], np.linspace(0, 2.5, 51)), -1).reshape(-1, 3)
    lm.add(wall)
    lm.add(wall + 0.001)                                     # the same voxels again
    xyz, hits = lm.voxels()
    assert len(xyz) < len(wall) and hits.max() >= 2
    assert np.abs(xyz[:, 1] - 1.0).max() <= 0.05
    meta = lm.save(tmp_path, pois=[{"xyz": [1, 0.9, 0], "verdict": "confirmed", "id": "C0"}],
                   path_xy=[[0, 0], [1, 0.5]], truth=[{"xyz": [1, 0.95, 0], "id": "v1"}])
    head = (tmp_path / "lidar_map.ply").read_bytes()[:300].decode(errors="ignore")
    assert f"element vertex {meta['voxels']}" in head and (tmp_path / "lidar_map_3d.png").stat().st_size > 10000
    assert json.load(open(tmp_path / "lidar_map.json"))["voxels"] == meta["voxels"]
