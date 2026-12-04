"""Single-loop mission: object-level stain tracks, decision options, the 2-D mission environment, policies."""
import numpy as np

import sim_env  # noqa: F401
from analysis.tracks import Tracker


def test_far_photos_of_one_piece_join_one_track_and_close_ones_set_its_position():
    """Run 20261202_175007: one tape piece photographed from 2-3 m landed 0.5-1.3 m off along the ray and was split
    into C1-C4. Far sightings are uncertain, so they join; the position ends up where the close photos put it."""
    rng = np.random.default_rng(0)
    tr = Tracker()
    true = np.array([2.0, 0.1])
    f = 0
    for cam_x, n in ((-1.0, 8), (-0.5, 8), (0.5, 6), (1.0, 6)):    # walking towards it
        cam = np.array([cam_x, 0.0])
        r = np.linalg.norm(true - cam)
        for _ in range(n):
            f += 1
            meas = true + (true - cam) / r * 0.08 * r * r + rng.normal(0, 0.02, 2)   # range-growing bias
            tr.add(f, meas, cam, sim=0.95 if r < 1.5 else 0.6)
    tr.merge()
    assert len(tr.tracks) == 1
    t = tr.tracks[0]
    assert np.linalg.norm(t.xy - true) < 0.25
    assert t.similarity > 0.9                      # judged by its closest photos


def test_two_pieces_half_a_metre_apart_stay_apart_up_close():
    tr = Tracker()
    for f in range(10):
        cam = np.array([0.0, 0.3 * (f % 2)])
        tr.add(f, [1.0, 0.0], cam, 0.95)
        tr.add(f, [1.0, 0.55], cam, 0.95)
    tr.merge()
    assert len(tr.tracks) == 2


def test_track_is_confirmed_only_from_close_vinyl_like_photos_from_two_viewpoints():
    tr = Tracker()
    for f in range(4):                             # one spot, far away
        tr.add(f, [3.0, 0.0], [0.0, 0.0], 0.95)
    assert not tr.tracks[0].confirmed
    for f in range(4, 6):                          # close, but one viewpoint
        tr.add(f, [3.0, 0.0], [2.0, 0.0], 0.95)
    assert not tr.tracks[0].confirmed
    tr.add(6, [3.0, 0.0], [3.0, -1.2], 0.95)       # close, from the side
    assert tr.tracks[0].confirmed
    tr2 = Tracker()                                # a red object unlike the tape never confirms
    for f in range(8):
        tr2.add(f, [1.0, 0.0], [0.0, 0.4 * (f % 3)], 0.2)
    assert not tr2.tracks[0].confirmed


def test_mission_env_runs_a_whole_mission_with_every_policy():
    from navigation.mission_policy import HeuristicPolicy, PhasedPolicy
    from navigation.rl.mission_env import MissionEnv
    for pol in (HeuristicPolicy(), PhasedPolicy()):
        env = MissionEnv()
        opts, g = env.reset(3)
        assert opts[-1].kind == "stop" and len(g) == 8
        while not env.done:
            opts, g, _ = env.step(pol.choose(opts, g))
        o = env.outcome()
        assert o["map_frac"] > 0.8 and o["minutes"] < 10 and o["decisions"] < 60


def test_env_copy_is_independent_for_teacher_rollouts():
    from navigation.rl.mission_env import MissionEnv
    env = MissionEnv()
    env.reset(4)
    t, xy = env.t, env.xy.copy()
    e = env.clone()
    e.step(0)
    assert env.t == t and np.allclose(env.xy, xy) and e.t > t


def test_learned_policy_scores_options(tmp_path):
    import torch
    from navigation.mission_policy import LearnedPolicy, make_net
    from navigation.rl.mission_env import MissionEnv
    p = tmp_path / "p.pt"
    torch.save({"state_dict": make_net(64).state_dict(), "hidden": 64}, p)
    pol = LearnedPolicy(str(p))
    env = MissionEnv()
    opts, g = env.reset(5)
    s = pol.scores(opts, g)
    assert s.shape == (len(opts),) and 0 <= pol.choose(opts, g) < len(opts)


def test_a_track_needs_one_uncut_photo_to_be_confirmed():
    """Sim building s6: a red bath mat cut off by the image edge looked vinyl-sized and was confirmed. Cut-off
    photos still count, but one photo must show the whole piece looking like vinyl."""
    from types import SimpleNamespace as NS
    cut, whole = NS(clipped=True), NS(clipped=False)
    tr = Tracker()
    for f, cam in enumerate(([0.0, 0.0], [0.0, 0.0], [0.3, -1.0], [0.3, -1.0])):
        tr.add(f, [1.0, 0.0], cam, 0.9, payload=cut)          # close, vinyl-like, but always cut off
    tr.add(9, [1.0, 0.0], [-1.0, 0.0], 0.1, payload=whole)    # the whole thing in view: far too big
    assert not tr.tracks[0].confirmed
    tr.add(10, [1.0, 0.0], [-1.0, 0.2], 0.9, payload=whole)   # a real piece: once seen whole, it confirms
    assert tr.tracks[0].confirmed


def test_a_blob_in_front_of_a_far_background_counts_as_cut_off():
    """A sliver of a far red object beside an edge (it took the edge's depth) is not a whole photo; a piece flat
    on a wall, at the wall's depth, is."""
    from types import SimpleNamespace
    from analysis.verify import occluded
    from sim_env.interfaces import CameraFrame, intrinsics_from_fovy
    W, H = 320, 240
    K = intrinsics_from_fovy(W, H, 60)
    depth = np.full((H, W), 1.5, np.float32)                   # a wall 1.5 m ahead
    f = CameraFrame(0.0, np.zeros((H, W, 3), np.uint8), depth, K, np.eye(4))
    bbox = (150, 110, 12, 12)
    b = SimpleNamespace(bbox=bbox, xyz=f.backproject(156, 116, 1.5))
    assert not occluded(f, b)                                  # on the wall
    depth[:, 162:] = 5.0                                       # the wall ends just right of it: open room behind
    assert occluded(f, b)
    depth[:, 162:] = np.inf                                    # nothing measured beside it: no evidence either way
    assert not occluded(f, b)


def test_check_spot_needs_a_clear_line_of_sight():
    """The spot for checking a track must see it: not the nearest spot behind a shelf corner."""
    from navigation.mission_policy import OptionConfig, check_spot, line_of_sight
    from navigation.occupancy import OccupancyGrid
    from navigation.planner import CostField
    g = OccupancyGrid(origin=(0.0, 0.0), size=(6.0, 6.0))
    g.logodds[:] = -2.0                                          # all free
    g.seen[:] = True
    r, c = g.to_cell(np.array([[3.0, 3.0]]))
    g.logodds[r[0] - 20:r[0] + 1, c[0]:c[0] + 4] = 5.0           # a shelf: x 3.0-3.2, y 2.0-3.0
    target = np.array([3.5, 3.4])
    assert not line_of_sight(g, [[2.5, 2.3]], target)[0]         # behind the shelf
    assert line_of_sight(g, [[2.5, 3.6]], target)[0]
    fld = CostField(g, g.costmap(robot_radius=0.2), np.array([1.0, 4.5]))
    xy, _ = check_spot(g, fld, g.obstacle_distance(), target, OptionConfig(min_clear=0.3))
    assert line_of_sight(g, [xy], target)[0]
