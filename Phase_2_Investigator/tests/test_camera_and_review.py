"""Camera check on the map, explore-first policy, and the review window's item list."""
import json
import math
import types

import numpy as np

from mapping.camera_freespace import CameraFreeSpace
from navigation.mission_policy import ExploreFirstPolicy
from navigation.occupancy import OccupancyGrid


def level_camera(h=0.37, W=960, H=540, hfov=86.5):
    f = (W / 2) / math.tan(math.radians(hfov / 2))
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
    T = np.eye(4)
    T[:3, :3] = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])   # camera looks along +x
    T[:3, 3] = [0, 0, h]
    return K, T


def floor_then_wall(dist, h=0.37, W=960, H=540):
    """Grey floor up to `dist` m ahead, a white wall above it."""
    K, T = level_camera(h, W, H)
    v_wall = int(K[1, 2] + K[1, 1] * h / dist)
    rgb = np.full((H, W, 3), 235, np.uint8)
    rgb[v_wall:] = (110, 110, 115)
    return types.SimpleNamespace(rgb=rgb, K=K, T_world_cam=T)


def test_floor_end_distance_and_veto_of_a_phantom_wall():
    g = OccupancyGrid(origin=(-1, -3), size=(8, 6), res=0.05)
    r, c = g.to_cell(np.array([1.5, 0.0]))
    g.logodds[r - 2:r + 3, c - 1:c + 2] = 3.0                 # a phantom LiDAR wall 1.5 m ahead
    rw, cw = g.to_cell(np.array([3.0, 0.0]))
    g.logodds[rw - 20:rw + 20, cw:cw + 2] = 3.0                # the real wall at 3 m
    cfs = CameraFreeSpace()
    f = floor_then_wall(3.0)
    us, vs = cfs.floor_ends(f.rgb)
    assert (vs[5:-5] > 0).all()
    for _ in range(3):
        cfs.update(g, f)
    occ = g.occupied()
    assert not occ[r, c]                                       # open floor seen 3 times: the phantom is gone
    assert occ[rw, cw]                                         # the real wall stays (the floor ends there)
    assert cfs.confirmed > 0


def test_camera_never_adds_a_wall():
    g = OccupancyGrid(origin=(-1, -3), size=(8, 6), res=0.05)
    CameraFreeSpace().update(g, floor_then_wall(2.0))
    assert not g.occupied().any()


def test_explore_first_takes_frontiers_while_there_are_any():
    class Inner:
        def scores(self, opts, g):
            return np.array([o.s for o in opts], np.float32)
    O = lambda kind, s: types.SimpleNamespace(kind=kind, s=s)
    p = ExploreFirstPolicy(Inner())
    assert p.choose([O("check", 9.0), O("frontier", 1.0), O("frontier", 2.0), O("stop", 5.0)], None) == 2
    assert p.choose([O("check", 9.0), O("view", 1.0), O("stop", 5.0)], None) == 0


def test_review_items_tour_first_then_other_candidates(tmp_path):
    from analysis.review_gui import load_items
    (tmp_path / "photo_tour").mkdir()
    (tmp_path / "photo_tour" / "C1.jpg").write_bytes(b"x")
    json.dump({"shots": [{"id": "C1", "photo": "photo_tour/C1.jpg", "found": True, "xyz": [1, 2, 0]}]},
              open(tmp_path / "photo_tour" / "photo_tour.json", "w"))
    json.dump({"candidates": [{"id": "C0", "verdict": "probable", "rank": 2, "xyz": [0, 0, 0]},
                              {"id": "C1", "verdict": "confirmed", "rank": 1, "xyz": [1, 2, 0]},
                              {"id": "C2", "verdict": "rejected", "rank": 3, "xyz": [0, 0, 0]}]},
              open(tmp_path / "verification.json", "w"))
    items = load_items(tmp_path)
    assert [i[0] for i in items] == ["C1", "C0"]
    assert items[0][1]["verdict"] == "confirmed" and items[0][1]["found"]


def test_review_map_marks_pieces_and_dog():
    from analysis.review_gui import render_map
    free = np.zeros((100, 100), bool)
    free[20:80, 20:80] = True
    occ = np.zeros_like(free)
    occ[19, 19:81] = True
    m = {"free": free, "occupied": occ, "origin": np.array([0.0, 0.0]), "res": 0.05,
         "path": np.array([[1.5, 1.5], [3.0, 3.0]]), "dog": (3.0, 3.0, 0.0)}
    items = [("C0", {"xyz": [2.0, 2.0, 0.0]}, None), ("C1", {"xyz": [3.5, 2.0, 0.3]}, None)]
    img, to_px = render_map(m, items, {"C0": {"vinyl": True}, "C1": {"vinyl": False}}, sel=0, size=300)
    assert img.shape == (300, 300, 3)
    u, v = to_px((2.0, 2.0))
    assert tuple(img[v, u]) == (30, 170, 30)                    # C0: green, labelled vinyl
    u, v = to_px((3.5, 2.0))
    assert tuple(img[v, u]) == (220, 40, 40)                    # C1: red, not vinyl


def test_close_photo_decides_the_verdict():
    import types
    from navigation.photo_tour import tour_verdicts
    c = lambda i, v: types.SimpleNamespace(id=i, verdict=v, reason="seen while exploring")
    cands = [c("C0", "probable"), c("C1", "confirmed"), c("C2", "confirmed"), c("C3", "unconfirmed")]
    shots = [{"id": "C0", "photo": "photo_tour/C0.jpg", "found": True, "distance_m": 1.3},
             {"id": "C1", "photo": "photo_tour/C1.jpg", "found": False, "distance_m": 1.1},
             {"id": "C2", "skipped": "no reachable spot with a clear view of it"}]
    changed = tour_verdicts(cands, shots)
    assert [x.verdict for x in cands] == ["confirmed", "rejected", "confirmed", "unconfirmed"]
    assert changed == ["C0 probable -> confirmed", "C1 confirmed -> rejected"]
    assert "not found in its close photo" in cands[1].reason


def test_orange_candidates_are_rejected():
    import types
    from analysis.verify import VerifyConfig, decide
    c = lambda hue: types.SimpleNamespace(hue=hue, revisit=None, passive="confirmed up close", frames=20,
                                          similarity=0.62, viewpoints=3, ratio=0.8, verdict="", reason="")
    cfg = VerifyConfig(max_hue=4.5)
    assert decide(c(6.0), cfg).verdict == "rejected"            # the orange rail part (run 16 C3)
    assert decide(c(4.0), cfg).verdict == "confirmed"           # the most orange vinyl piece seen (run 8 C7)
    assert decide(c(6.0), VerifyConfig()).verdict == "confirmed"   # off unless set
