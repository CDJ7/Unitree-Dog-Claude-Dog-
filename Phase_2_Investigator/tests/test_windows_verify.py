"""Window-vs-wall map (navigation/windows.py) and stain verification (analysis/verify.py) on synthetic data."""
import math
from types import SimpleNamespace

import numpy as np

from analysis.verify import Candidate, EvidenceLog, Sighting, VerifyConfig, cluster, decide, passive_evidence
from navigation.occupancy import OccupancyGrid
from navigation.windows import WindowMap
from sim_env.interfaces import CameraFrame

W, H, F = 480, 270, 240.0
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1.0]])


def cam_T(x=0.0, y=0.0, yaw=0.0, z=0.4):
    """OpenCV camera (x right, y down, z forward) at (x, y, z) looking along yaw, level."""
    fwd = np.array([math.cos(yaw), math.sin(yaw), 0])
    left = np.array([-math.sin(yaw), math.cos(yaw), 0])
    T = np.eye(4)
    T[:3, :3] = np.stack([-left, [0, 0, -1.0], fwd], 1)
    T[:3, 3] = (x, y, z)
    return T


def frame(T):
    return CameraFrame(0.0, np.zeros((H, W, 3), np.uint8), np.full((H, W), np.inf, np.float32), K, T, "test")


def grid_with_wall_at(x_wall):
    g = OccupancyGrid(origin=(-1.0, -3.0), size=(7.0, 6.0))
    g.seen[:] = True
    g.logodds[:] = -1.0
    r, c = g.to_cell(np.array([[x_wall, y] for y in np.arange(-2.5, 2.5, 0.05)]))
    g.logodds[r, c] = 3.0
    return g


def box(T, x, y0, y1, z0, z1):
    """Image bbox of the world rectangle x = const, y in [y0, y1], z in [z0, z1]."""
    f = frame(T)
    uv, _ = f.project(np.array([[x, y, z] for y in (y0, y1) for z in (z0, z1)]))
    return (float(uv[:, 0].min()), float(uv[:, 1].min()), float(uv[:, 0].max()), float(uv[:, 1].max()))


def test_window_above_a_sill_is_labelled_on_the_wall():
    g = grid_with_wall_at(2.0)
    wm = WindowMap(g)
    for y in (0.0, 0.6, -0.6):                       # three viewpoints
        T = cam_T(y=y)
        wm.observe(frame(T), [SimpleNamespace(bbox=box(T, 2.0, -0.5, 0.5, 0.9, 1.5), label="window")])
    win = wm.window_cells()
    assert win.any()
    xy = g.to_xy(*np.nonzero(win))
    assert np.all(np.abs(xy[:, 0] - 2.0) < 0.1) and not wm.glass_cells().any()
    seg = wm.segments()
    assert seg and seg[0]["kind"] == "window" and seg[0]["length_m"] > 0.4


def test_floor_length_glass_becomes_a_virtual_wall():
    g = grid_with_wall_at(4.0)                       # the LiDAR saw through the glass to something at 4 m
    wm = WindowMap(g)
    r, c = g.to_cell(np.array([2.0, 0.0]))
    assert not g.occupied()[r, c]
    for y in (0.0, 0.6, -0.6):
        T = cam_T(y=y)
        wm.observe(frame(T), [SimpleNamespace(bbox=box(T, 2.0, -0.4, 0.4, 0.0, 2.0), label="glass door")])
    assert wm.glass_cells().any()
    assert g.occupied()[r, c] or g.occupied()[r, c - 1] or g.occupied()[r, c + 1]
    assert wm.segments()[0]["kind"].startswith("glass")


def test_false_positive_from_one_spot_is_ignored():
    g = grid_with_wall_at(2.0)
    wm = WindowMap(g)
    T = cam_T()
    for _ in range(10):                              # the dog stands still: the same detection every frame
        wm.observe(frame(T), [SimpleNamespace(bbox=box(T, 2.0, -0.1, 0.1, 0.9, 1.2), label="window", conf=0.9)])
    assert not wm.window_cells().any()
    T2 = cam_T(y=0.6)                                # low confidence from elsewhere does not count either
    wm.observe(frame(T2), [SimpleNamespace(bbox=box(T2, 2.0, -0.1, 0.1, 0.9, 1.2), label="window", conf=0.3)])
    assert not wm.window_cells().any()


def test_cluster_keeps_neighbouring_trail_marks_apart():
    sights = []
    for k, x in enumerate((1.0, 1.45, 1.9)):         # a drip trail: marks 0.45 m apart
        for j in range(8):
            sights.append(Sighting(len(sights), 0, "explore", np.array([x + 0.03 * np.sin(j), 0.02 * j, 0]), "floor",
                                   10.0, (0, 0, 1, 1), np.zeros(2), 0.0, j))
    assert len(cluster(sights, 0.25)) == 3


def _log_with(views, hits):
    """views: list of camera poses T; hits: {xyz tuple: [view indices where it was detected]}."""
    log = EvidenceLog.__new__(EvidenceLog)
    log.views = [(float(i), T, K, W, H, "explore") for i, T in enumerate(views)]
    log.sightings, log.phase = [], "explore"
    for xyz, idx in hits.items():
        for i in idx:
            T = views[i]
            z = T[:3, 2]
            log.sightings.append(Sighting(len(log.sightings), float(i), "explore", np.array(xyz, float), "floor",
                                          20.0, (0, 0, 5, 5), T[:2, 3].copy(), math.atan2(z[1], z[0]), i))
    return log


def test_real_mark_beats_a_one_off_detection():
    # camera pitched down so the floor 1-3 m ahead is in view; the dog looks at the spot from 3 places
    def T(x, y, yaw):
        t = cam_T(x, y, yaw)
        p = math.radians(25)
        Rp = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
        t[:3, :3] = t[:3, :3] @ Rp.T
        return t
    views = [T(0, 0, 0)] * 6 + [T(0, -1.2, math.radians(40))] * 5 + [T(0, 1.2, math.radians(-40))] * 5
    real, fake = (1.5, 0.0, 0.0), (1.3, 0.8, 0.0)
    log = _log_with(views, {real: list(range(0, 16, 1))[:13], fake: [3]})
    cands = passive_evidence(log, None, VerifyConfig())
    by = {tuple(np.round(c.xyz, 1)): c for c in cands}
    r, f = by[(1.5, 0.0, 0.0)], by[(1.3, 0.8, 0.0)]
    assert r.passive == "strong" and r.rank == 1 and r.viewpoints >= 2
    assert f.passive == "too few sightings"
    assert decide(r).verdict == "probable" and decide(f).verdict == "rejected"


def test_revisit_overrides_passive_evidence():
    c = Candidate("C0", np.zeros(3), passive="strong", frames=9, viewpoints=3, ratio=0.6)
    c.revisit = {"photos_in_view": 6, "photos_detected": 0, "result": "detected in 0/6 photos"}
    assert decide(c).verdict == "rejected"
    c.revisit = {"photos_in_view": 6, "photos_detected": 5, "result": "detected in 5/6 photos"}
    assert decide(c).verdict == "confirmed"
    c.revisit = {"photos_in_view": 0, "photos_detected": 0, "result": "could not reach a view"}
    assert decide(c).verdict == "probable"


def test_vinyl_like_marks_rank_first_and_clutter_is_rejected():
    """Run 20261202_170531: vinyl area ~9, hue ~1, sat ~120; a red machine part area ~129; an orange robot
    part hue ~10. The similar mark is ranked first, kept, and the clutter is rejected without a revisit."""
    from analysis.verify import similarity
    mark = {"area": 9.0}
    cfg = VerifyConfig(mark=mark)
    T = cam_T()
    z = T[:3, 2]
    looks = {(1.5, 0.0): (129.0, -3.0, 160.0), (1.5, 1.5): (10.0, 10.0, 140.0), (1.5, -1.5): (9.0, 1.0, 120.0)}
    log = EvidenceLog.__new__(EvidenceLog)
    log.views, log.phase, log.mark = [(float(i), T, K, W, H, "explore") for i in range(10)], "explore", mark
    log.sightings = []
    for (x, y), (area, hue, sat) in looks.items():
        for i in range(10):
            s = Sighting(len(log.sightings), float(i), "explore", np.array([x, y, 0.0]), "floor", area,
                         (0, 0, 5, 5), np.array([0.0, 0.6 * (i % 3)]), math.atan2(z[1], z[0]) + 0.6 * (i % 3), i,
                         hue=hue, sat=sat, fill=0.85)
            s.sim = similarity(s, mark)
            log.sightings.append(s)
    cands = passive_evidence(log, None, cfg)
    for c in cands:
        decide(c, cfg)
    assert tuple(np.round(cands[0].xyz[:2], 1)) == (1.5, -1.5) and cands[0].similarity > 0.9
    assert cands[0].verdict == "probable"
    assert all(c.verdict == "rejected" and "unlike the vinyl" in c.reason for c in cands[1:])
