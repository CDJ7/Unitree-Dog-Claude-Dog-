"""LiDAR proximity guard for keyboard driving: keep a set gap between the dog's body and everything.

Used by main_wifi.py in place of the Go2's built-in obstacle avoidance, whose stopping distance is fixed in the
firmware and too large for a small room. Works on LiDAR points in the dog's body frame (x forward, y left, z up,
origin at the body centre) and only ever reduces a velocity command:

  * walking (vx / vy): blocked in a direction when an obstacle is within gap_m + reaction_s x speed of the
    body's side facing that way (front, rear, left, right edge of the footprint). The other directions stay
    free, so the dog can always back away or step aside.
  * turning: blocked when an obstacle is inside the circle the footprint sweeps when it turns, plus gap_m.
  * no fresh LiDAR or pose: everything is blocked.

Pure numpy, no robot code: see tests/test_proximity_guard.py.
"""
import math

import numpy as np


def yaw_from_quaternion(x, y, z, w):
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def odom_to_body(points, pos, yaw):
    """(N, 3) odometry-frame points -> body frame, given the dog's odometry position (x, y, z) and yaw."""
    p = np.asarray(points, float).reshape(-1, 3) - np.asarray(pos, float)[None, :3]
    c, s = math.cos(yaw), math.sin(yaw)
    return np.column_stack((c * p[:, 0] + s * p[:, 1], -s * p[:, 0] + c * p[:, 1], p[:, 2]))


def _kth(values, k):
    if len(values) < k:
        return math.inf
    return float(np.partition(values, k - 1)[k - 1])


def clearances(body_pts, cfg):
    """Free space (m) from each side of the footprint: dict front/rear/left/right/turn. inf = nothing seen.
    'turn' is the gap between the swept circle and the nearest obstacle."""
    f, r, hw = cfg["body_front_m"], cfg["body_rear_m"], cfg["body_half_width_m"]
    k = max(int(cfg["min_points"]), 1)
    p = np.asarray(body_pts, float).reshape(-1, 3)
    p = p[np.isfinite(p).all(1) & (p[:, 2] >= cfg["z_min"]) & (p[:, 2] <= cfg["z_max"])]
    p = p[np.hypot(p[:, 0], p[:, 1]) <= cfg["lookahead_m"]]
    x, y = p[:, 0], p[:, 1]
    inside = (x <= f) & (x >= -r) & (np.abs(y) <= hw)              # the dog's own body / legs, if in the map
    x, y = x[~inside], y[~inside]
    along = np.abs(y) <= hw
    beside = (x <= f) & (x >= -r)
    sweep = math.hypot(max(f, r), hw)
    return {
        "front": _kth(x[along & (x > f)] - f, k),
        "rear": _kth(-r - x[along & (x < -r)], k),
        "left": _kth(y[beside & (y > hw)] - hw, k),
        "right": _kth(-hw - y[beside & (y < -hw)], k),
        "turn": _kth(np.hypot(x, y) - sweep, k),
    }


def limit(vx, vy, wz, clear, cfg):
    """Apply the guard to one command. clear: clearances() result, or None when there is no fresh data.
    Returns (vx, vy, wz, list of blocked motions)."""
    if clear is None:
        return 0.0, 0.0, 0.0, (["all (no LiDAR)"] if (vx or vy or wz) else [])
    gap, react = cfg["gap_m"], cfg["reaction_s"]
    blocked = []
    if vx > 0 and clear["front"] < gap + react * vx:
        vx = 0.0; blocked.append("forward")
    if vx < 0 and clear["rear"] < gap + react * -vx:
        vx = 0.0; blocked.append("back")
    if vy > 0 and clear["left"] < gap + react * vy:
        vy = 0.0; blocked.append("left")
    if vy < 0 and clear["right"] < gap + react * -vy:
        vy = 0.0; blocked.append("right")
    if wz and cfg.get("check_turns", True) and clear["turn"] < gap:
        wz = 0.0; blocked.append("turn")
    return vx, vy, wz, blocked


def describe(clear):
    """Short overlay text: distances in m from each side of the body."""
    if clear is None:
        return "guard: no fresh LiDAR - motion blocked"
    fmt = lambda v: " -- " if math.isinf(v) else f"{v:4.2f}"     # noqa: E731
    return "guard m: F {} B {} L {} R {} turn {}".format(*(fmt(clear[k]) for k in ("front", "rear", "left", "right", "turn")))
