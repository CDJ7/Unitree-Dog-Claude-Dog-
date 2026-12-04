"""LiDAR proximity guard (main_wifi.py): frame conversion, clearances from the body, and command limiting."""
import math
import os
import sys

import numpy as np
import pytest
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import proximity_guard as pg  # noqa: E402

CFG = yaml.safe_load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                       "config.yaml")))["proximity_guard"]


def wall(x=None, y=None, n=20, z=0.0):
    """A short wall of points at body-frame x (across) or y (along)."""
    s = np.linspace(-0.15, 0.15, n)
    if x is not None:
        return np.column_stack((np.full(n, x), s, np.full(n, z)))
    return np.column_stack((s, np.full(n, y), np.full(n, z)))


def test_odom_to_body_rotates_and_shifts():
    # dog at (1, 2) facing +y (yaw 90 deg): a point 1 m further along +y is 1 m straight ahead
    b = pg.odom_to_body([[1.0, 3.0, 0.5]], (1.0, 2.0, 0.3), math.pi / 2)
    assert b[0] == pytest.approx([1.0, 0.0, 0.2], abs=1e-9)


def test_yaw_from_quaternion():
    assert pg.yaw_from_quaternion(0, 0, math.sin(0.4), math.cos(0.4)) == pytest.approx(0.8)


def test_clearances_measured_from_body_edges():
    f, hw = CFG["body_front_m"], CFG["body_half_width_m"]
    c = pg.clearances(np.vstack((wall(x=f + 0.30), wall(y=hw + 0.05))), CFG)
    assert c["front"] == pytest.approx(0.30)
    assert c["left"] == pytest.approx(0.05)
    assert math.isinf(c["rear"]) and math.isinf(c["right"])


def test_floor_ceiling_and_own_body_ignored():
    pts = np.vstack((wall(x=CFG["body_front_m"] + 0.2, z=-0.31),     # floor
                     wall(x=CFG["body_front_m"] + 0.2, z=0.6),       # table top
                     wall(x=0.0, z=0.0)))                            # inside the footprint (own body)
    c = pg.clearances(pts, CFG)
    assert all(math.isinf(v) for v in c.values())


def test_single_stray_voxel_ignored():
    p = np.array([[CFG["body_front_m"] + 0.02, 0.0, 0.0]])
    assert math.isinf(pg.clearances(p, CFG)["front"])


def test_forward_blocked_at_gap_plus_speed_margin_others_free():
    c = pg.clearances(wall(x=CFG["body_front_m"] + 0.15), CFG)    # 15 cm ahead of the nose
    # at 0.25 m/s the stop distance is 0.10 + 0.4 * 0.25 = 0.20 m -> blocked
    vx, vy, wz, blocked = pg.limit(0.25, 0.0, 0.0, c, CFG)
    assert vx == 0.0 and blocked == ["forward"]
    # creeping (0.05 m/s -> 0.12 m) is still allowed at 15 cm
    assert pg.limit(0.05, 0.0, 0.0, c, CFG)[0] == 0.05
    # backing away is always allowed
    assert pg.limit(-0.25, 0.0, 0.0, c, CFG)[0] == -0.25


def test_sideways_blocked_only_towards_the_obstacle():
    c = pg.clearances(wall(y=-(CFG["body_half_width_m"] + 0.08)), CFG)   # 8 cm off the right side
    assert pg.limit(0.0, -0.2, 0.0, c, CFG)[3] == ["right"]
    assert pg.limit(0.0, 0.2, 0.0, c, CFG)[1] == 0.2


def test_turn_blocked_only_when_the_body_would_come_within_the_gap():
    hw, front = CFG["body_half_width_m"], CFG["body_front_m"]
    # a post 15 cm off the left side, level with the front corner: turning left swings that corner into it
    post = np.array([[front - 0.03, hw + 0.15, 0.0]] * 3)
    c = pg.clearances(post, CFG)
    assert pg.limit(0, 0, 0.45, c, CFG)[3] == ["turn"]
    assert pg.limit(0, 0, -0.45, c, CFG)[2] == -0.45              # turning right moves the corner away
    # a short wall 26 cm off the side, beside the middle of the body: inside the swept circle + gap (the old
    # rule blocked this), but turning keeps the body more than 10 cm away
    side = pg.clearances(wall(y=hw + 0.26), CFG)
    assert side["turn"] < CFG["gap_m"]
    assert pg.limit(0, 0, 0.45, side, CFG)[2] == 0.45
    assert pg.limit(0, 0, 0.45, c, dict(CFG, check_turns=False))[2] == 0.45


def test_turn_allowed_when_it_moves_the_body_away():
    # already closer than the gap (a box 6 cm off the front-left corner): a turn that increases the gap is fine
    hw, front = CFG["body_half_width_m"], CFG["body_front_m"]
    box = np.array([[front + 0.04, hw + 0.04, 0.0]] * 3)
    c = pg.clearances(box, CFG)
    assert pg.limit(0, 0, -0.45, c, CFG)[2] == -0.45
    assert pg.limit(0, 0, 0.45, c, CFG)[2] == 0.0


def test_no_data_blocks_everything():
    assert pg.limit(0.2, 0.1, 0.5, None, CFG) == (0.0, 0.0, 0.0, ["all (no LiDAR)"])
    assert pg.limit(0.0, 0.0, 0.0, None, CFG)[3] == []


def test_teleop_velocity_filter_applied():
    from teleop import FakeSportClient, Teleop
    cfg = yaml.safe_load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                           "config.yaml")))["control"]
    t = Teleop(cfg, client=FakeSportClient())
    t.velocity_filter = lambda vx, vy, wz: (0.0, vy, wz)
    t.set_autonomy(0.2, 0.0, 0.3)
    t.start(use_keyboard=False)
    try:
        import time
        time.sleep(0.2)
        moves = [c[2] for c in t._client.calls if c[1] == "Move"]
    finally:
        t.shutdown()
    assert moves and all(m[0] == 0.0 and m[2] == 0.3 for m in moves)


def test_obstacle_off_a_corner_blocks_the_move_towards_it():
    # the end of a wall 5 cm beyond the front-left corner, diagonally: not ahead, not alongside
    hw, front = CFG["body_half_width_m"], CFG["body_front_m"]
    post = np.array([[front + 0.04, hw + 0.04, 0.0]] * 3)
    c = pg.clearances(post, CFG)
    assert c["front"] == math.inf and c["left"] == math.inf            # the side rules do not see it
    vx, vy, wz, blocked = pg.limit(0.0, 0.15, 0.0, c, CFG)              # stepping left, past it
    assert vy == 0.0 and blocked == ["left (corner)"]
    assert pg.limit(0.0, -0.15, 0.0, c, CFG)[1] == -0.15               # stepping right, away: fine
    assert pg.limit(-0.15, 0.0, 0.0, c, CFG)[0] == -0.15               # backing away: fine
