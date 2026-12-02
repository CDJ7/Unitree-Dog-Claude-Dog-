"""LiDAR proximity guard for keyboard driving: keep a set gap between the dog's body and everything.

Used by main_wifi.py in place of the Go2's built-in obstacle avoidance, whose stopping distance is fixed in the
firmware and too large for a small room. Works on LiDAR points in the dog's body frame (x forward, y left, z up,
origin at the body centre) and only ever reduces a velocity command:

  * walking (vx / vy): blocked in a direction when an obstacle is within gap_m + reaction_s x speed of the
    body's side facing that way (front, rear, left, right edge of the footprint). The other directions stay
    free, so the dog can always back away or step aside.
  * turning: the footprint (a rectangle) is moved along the commanded motion for reaction_s; the turn is
    blocked only if that brings the body closer than gap_m to an obstacle (and closer than it already is).
    Earlier this blocked any turn with something inside the whole swept circle + gap (~0.49 m from the
    centre), which stopped the dog with 15 cm to spare beside it.
  * any motion: the footprint is moved along the whole command for reaction_s; components that would bring the
    body within gap_m of an obstacle (and closer than it already is) are dropped. This catches obstacles
    diagonally off a corner, which the per-side rules above do not look at.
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


class Clearances(dict):
    """clearances() result: the distances, plus .xy = nearby obstacle points (body frame) for the turn check."""
    xy = None


def footprint_gap(xy, cfg, vx=0.0, vy=0.0, wz=0.0, horizon=0.0, steps=4):
    """Smallest gap (m) between the body rectangle and the points xy (body frame, (N, 2)) while driving
    (vx, vy, wz) for `horizon` seconds (sampled at `steps` instants, plus now). inf when no points.
    The k-th nearest point (k = min_points) counts, as in clearances()."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    k = max(int(cfg["min_points"]), 1)
    if len(xy) < k:
        return math.inf
    f, r, hw = cfg["body_front_m"], cfg["body_rear_m"], cfg["body_half_width_m"]
    best = math.inf
    for tau in np.linspace(0.0, horizon, steps + 1) if horizon > 0 else (0.0,):
        th = wz * tau
        if abs(wz) > 1e-6:
            dx = (vx * math.sin(th) - vy * (1 - math.cos(th))) / wz
            dy = (vx * (1 - math.cos(th)) + vy * math.sin(th)) / wz
        else:
            dx, dy = vx * tau, vy * tau
        c, s = math.cos(th), math.sin(th)
        d = xy - np.array([dx, dy])
        q = np.column_stack((c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]))   # into the moved body frame
        gx = np.maximum(np.maximum(q[:, 0] - f, -r - q[:, 0]), 0.0)
        gy = np.maximum(np.abs(q[:, 1]) - hw, 0.0)
        best = min(best, _kth(np.hypot(gx, gy), k))
    return best


def clearances(body_pts, cfg):
    """Free space (m) from each side of the footprint: dict front/rear/left/right/turn. inf = nothing seen.
    'turn' is the gap between the swept circle and the nearest obstacle (shown on the overlay; turning itself is
    checked against the real footprint, see limit()). Its .xy attribute keeps the points for that check."""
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
    out = Clearances({
        "front": _kth(x[along & (x > f)] - f, k),
        "rear": _kth(-r - x[along & (x < -r)], k),
        "left": _kth(y[beside & (y > hw)] - hw, k),
        "right": _kth(-hw - y[beside & (y < -hw)], k),
        "turn": _kth(np.hypot(x, y) - sweep, k),
    })
    out.xy = np.column_stack((x, y))[np.hypot(x, y) <= sweep + 0.5]
    return out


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
    if wz and cfg.get("check_turns", True) and clear["turn"] < gap:   # something inside the swept circle + gap
        xy = getattr(clear, "xy", None)
        if xy is None:                                              # no points kept: the conservative rule
            wz = 0.0; blocked.append("turn")
        else:
            now = footprint_gap(xy, cfg)
            moving = footprint_gap(xy, cfg, vx, vy, wz, max(react, 0.25))
            if moving < gap and moving < now - 1e-3:               # would come within gap_m (or closer still)
                wz = 0.0; blocked.append("turn")
    # the whole motion against the real footprint: the side rules above only look straight ahead / behind /
    # alongside the body, so an obstacle diagonally off a corner (the end of a wall when stepping sideways out
    # of a gap) is caught only here. Keep as much of the command as passes, dropping components.
    xy = getattr(clear, "xy", None)
    if xy is not None and len(xy) and (vx or vy or wz):
        horizon = max(react, 0.25)
        now = footprint_gap(xy, cfg)

        def ok(m):
            mv = footprint_gap(xy, cfg, *m, horizon)
            return mv >= gap or mv >= now - 1e-3

        turns = cfg.get("check_turns", True)
        wz_c = wz if turns else 0.0                                  # check_turns off: turning is never limited
        if not ok((vx, vy, wz_c)):
            names = {0: "forward" if vx > 0 else "back", 1: "left" if vy > 0 else "right", 2: "turn"}
            full = (vx, vy, wz_c)
            keep = None
            drops = ((2,), (1,), (0,), (1, 2), (0, 2), (0, 1)) if turns else ((1,), (0,), (0, 1))
            for drop in drops:
                m = tuple(0.0 if i in drop else v for i, v in enumerate(full))
                if any(m) and ok(m):
                    keep = m
                    break
            keep = keep or (0.0, 0.0, 0.0)
            blocked += [names[i] + " (corner)" for i in range(3) if full[i] and not keep[i]]
            vx, vy = keep[0], keep[1]
            wz = keep[2] if turns else wz
    return vx, vy, wz, blocked


def describe(clear):
    """Short overlay text: distances in m from each side of the body."""
    if clear is None:
        return "guard: no fresh LiDAR - motion blocked"
    fmt = lambda v: " -- " if math.isinf(v) else f"{v:4.2f}"     # noqa: E731
    return "guard m: F {} B {} L {} R {} turn {}".format(*(fmt(clear[k]) for k in ("front", "rear", "left", "right", "turn")))
