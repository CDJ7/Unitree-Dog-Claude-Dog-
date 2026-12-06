"""Local control: pure pursuit along the global path + a LiDAR safety layer.

Safety layer (independent of the map, so it also protects against anything the
map got wrong):
- obstacle points = the current planar scan + low 3D-cloud points (z 0.04-0.7 m)
  from the last second, in the robot frame;
- forward clearance = distance from the front of the body to the nearest point
  inside the body's corridor (half width + margin); speed scales down from
  `slow_dist` and is zero below `stop_dist`; the same for reversing;
- turning on the spot is refused when a point is inside the body's sweep circle
  (its corners would hit), and the robot backs off first.

Go2 body (standing): 0.70 x 0.31 m, so half length 0.35, half width 0.155,
corner radius 0.38 m from the base centre.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from navigation.velocity import NAV_LIMITS


@dataclass
class SafetyConfig:
    half_length: float = 0.35
    half_width: float = 0.155
    corridor_margin: float = 0.03
    stop_dist: float = 0.20          # clearance (m) at which forward motion stops
    slow_dist: float = 0.60          # clearance at which slowing starts
    sweep_radius: float = 0.40       # turning in place needs this much room around the centre
    cloud_memory_s: float = 1.0


class SafetyLayer:
    def __init__(self, cfg: SafetyConfig = SafetyConfig()):
        self.cfg = cfg
        self.cloud = deque()             # (t, points_world (N,3))
        self.last = {"front": np.inf, "rear": np.inf, "nearest": np.inf, "limited": False}
        self.turn_blocked = False

    def observe(self, scan):
        pw = scan.points_world()
        band = pw[(pw[:, 2] > 0.04) & (pw[:, 2] < 0.70)]
        self.cloud.append((scan.t, band))
        while self.cloud and scan.t - self.cloud[0][0] > self.cfg.cloud_memory_s:
            self.cloud.popleft()
        self.scan = scan

    def _points_robot(self, state, extra=None):
        pts = [self.scan.scan_points_world()[:, :2]] + [c[:, :2] for _, c in self.cloud]
        if extra is not None and len(extra):
            pts.append(np.asarray(extra)[:, :2])
        p = np.vstack([x for x in pts if len(x)]) if any(len(x) for x in pts) else np.zeros((0, 2))
        c, s = np.cos(state.yaw), np.sin(state.yaw)
        d = p - state.position[:2]
        return np.column_stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]])

    def filter(self, state, vx, vy, wz, map_points=None):
        """Clip a (vx, vy, wz) command so it cannot drive into an obstacle.

        map_points: obstacle xy from the occupancy grid near the robot (covers low
        objects the LiDAR can no longer see up close)."""
        cfg = self.cfg
        p = self._points_robot(state, map_points)
        hw = cfg.half_width + cfg.corridor_margin
        inside = np.abs(p[:, 1]) < hw
        front = p[inside & (p[:, 0] > 0), 0] - cfg.half_length
        rear = -p[inside & (p[:, 0] < 0), 0] - cfg.half_length
        f = float(front.min()) if len(front) else np.inf
        r = float(rear.min()) if len(rear) else np.inf
        nearest = float(np.min(np.linalg.norm(p, axis=1))) if len(p) else np.inf
        limited = False

        def scale(clear):
            return float(np.clip((clear - cfg.stop_dist) / (cfg.slow_dist - cfg.stop_dist), 0.0, 1.0))

        if vx > 0 and scale(f) < 1:
            vx *= scale(f)
            limited = True
        if vx < 0 and scale(r) < 1:
            vx *= scale(r)
            limited = True
        if vy != 0:
            side = p[(np.abs(p[:, 0]) < cfg.half_length + 0.05) & (np.sign(p[:, 1]) == np.sign(vy)), 1]
            sclear = float(np.min(np.abs(side))) - cfg.half_width if len(side) else np.inf
            if sclear < cfg.stop_dist:
                vy, limited = 0.0, True
        if abs(wz) > 1e-3 and nearest < cfg.sweep_radius and self.motion_hits(p, vx, wz, 0.3, vy=vy):
            wz, limited = 0.0, True
            self.turn_blocked = True
        else:
            self.turn_blocked = False
        self.last = {"front": f, "rear": r, "nearest": nearest, "limited": limited}
        return vx, vy, wz


    @staticmethod
    def _moved(points, vx, vy, wz, tau):
        """Points expressed in the body frame after driving (vx, vy, wz) for tau seconds."""
        th = wz * tau
        if abs(wz) > 1e-6:
            dx = (vx * np.sin(th) - vy * (1 - np.cos(th))) / wz
            dy = (vx * (1 - np.cos(th)) + vy * np.sin(th)) / wz
        else:
            dx, dy = vx * tau, vy * tau
        c, s = np.cos(-th), np.sin(-th)
        d = points - np.array([dx, dy])
        return np.column_stack([c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1]])

    def motion_hits(self, p, vx, wz, horizon=0.5, margin=0.03, vy=0.0):
        """Would driving (vx, vy, wz) for `horizon` s put the body footprint on a point? (robot-frame points)"""
        cfg = self.cfg
        hl, hw = cfg.half_length + margin, cfg.half_width + margin
        reach = cfg.sweep_radius + (abs(vx) + abs(vy)) * horizon + 0.1
        near = p[np.linalg.norm(p, axis=1) < reach]
        if not len(near):
            return False

        def clearance(q):                       # per point: distance to the real body rectangle (0 inside it)
            dx = np.maximum(np.abs(q[:, 0]) - cfg.half_length, 0)
            dy = np.maximum(np.abs(q[:, 1]) - cfg.half_width, 0)
            return np.hypot(dx, dy)
        c0 = clearance(near)
        # Straight and sideways moves: a point counts only if the move puts it inside the margin-inflated
        # footprint AND brings it closer to the body. Points already within the margin (a door frame grazing the
        # rear) then no longer block moves that carry the body away from them; before, every move "hit" and
        # the robot stayed wedged in the S1 bathroom doorway (18 Nov 2026).
        # Moves that turn keep the strict rule (any point inside the inflated footprint): the legs stick out
        # past the body rectangle, and the relaxed rule let a rear leg scrape a wall while turning in a corner.
        strict = abs(wz) > 1e-6
        for frac in (0.25, 0.5, 0.75, 1.0):
            q = self._moved(near, vx, vy, wz, horizon * frac)
            inside = (np.abs(q[:, 0]) < hl) & (np.abs(q[:, 1]) < hw)
            if np.any(inside if strict else inside & (clearance(q) < c0 - 1e-3)):
                return True
        return False

    def _footprint_clearance(self, q):
        """Distance from the body rectangle to the nearest point (q in body frame)."""
        cfg = self.cfg
        dx = np.maximum(np.abs(q[:, 0]) - cfg.half_length, 0)
        dy = np.maximum(np.abs(q[:, 1]) - cfg.half_width, 0)
        return float(np.min(np.hypot(dx, dy))) if len(q) else 9.0

    def free_maneuver(self, state, desired_turn, map_points=None, horizon=0.8, allowed=None):
        """(vx, vy, wz) for a short collision-free move that best frees the robot.

        Candidates: turns, arcs, straight and sideways steps. Each is scored by the
        body's clearance after the move, plus a bonus for turning toward
        `desired_turn` (sign of the heading error). None if nothing is free. allowed: optional
        (vx, vy, wz) -> bool, e.g. the real dog's LiDAR guard; candidates it would refuse are skipped."""
        p = self._points_robot(state, map_points)
        near = p[np.linalg.norm(p, axis=1) < 1.5]
        s = 1.0 if desired_turn >= 0 else -1.0
        cands = [(0.0, 0.0, 0.4 * s), (-0.12, 0.0, 0.4 * s), (0.12, 0.0, 0.4 * s), (-0.12, 0.0, -0.4 * s),
                 (0.12, 0.0, -0.4 * s), (-0.15, 0.0, 0.0), (0.15, 0.0, 0.0), (0.0, 0.12, 0.0), (0.0, -0.12, 0.0),
                 (0.0, 0.12, 0.3 * s), (0.0, -0.12, 0.3 * s)]
        # Only moves that filter() lets through essentially unchanged: the escape move is executed through it,
        # and a candidate it zeroes or slows to a crawl is no escape. (S5, 19-24 Nov 2026: first a forward arc
        # with the nose inside stop_dist, then one the slow-down scaled to 8 mm/s, which turned the arc into a
        # blocked turn on the spot; the robot stayed wedged.)
        saved = (dict(self.last), self.turn_blocked)

        def passes_filter(vx, vy, wz):
            out = self.filter(state, vx, vy, wz, map_points=map_points)
            # what is left must still move the robot (the filter may strip part of a move: fine)
            return max(abs(out[0]), abs(out[1])) >= 0.06 or abs(out[2]) >= 0.2

        ranked = []
        for vx, vy, wz in cands:
            if self.motion_hits(near, vx, wz, horizon, vy=vy):
                continue
            if allowed is not None and not allowed(vx, vy, wz):
                continue
            score = self._footprint_clearance(self._moved(near, vx, vy, wz, horizon)) + 0.05 * (wz * s > 0)
            ranked.append((score, (vx, vy, wz)))
        ranked.sort(key=lambda r: -r[0])
        # the best-scoring move, unless the filter would zero it or slow it to a crawl: then the best one it passes
        choice = next((m for _, m in ranked if passes_filter(*m)), None)
        self.last, self.turn_blocked = saved
        return choice


def densify(path, step=0.05):
    """The path with points every `step` m along each segment."""
    path = np.asarray(path, float).reshape(-1, 2)
    if len(path) < 2:
        return path
    out = [path[:1]]
    for a, b in zip(path[:-1], path[1:]):
        n = max(int(np.ceil(np.linalg.norm(b - a) / step)), 1)
        out.append(a + (b - a) * (np.arange(1, n + 1) / n)[:, None])
    return np.vstack(out)


class PurePursuit:
    def __init__(self, lookahead=0.45, v_max=NAV_LIMITS.vx, w_max=NAV_LIMITS.wz, goal_tol=0.15,
                 turn_in_place=0.9):
        self.lookahead, self.v_max, self.w_max = lookahead, v_max, w_max
        self.goal_tol, self.turn_in_place = goal_tol, turn_in_place

    def command(self, state, path):
        """(vx, wz, done) to follow `path` (N, 2) from the robot's pose."""
        pos = state.position[:2]
        if path is None or len(path) == 0:
            return 0.0, 0.0, True
        d_goal = np.linalg.norm(path[-1] - pos)
        if d_goal < self.goal_tol:
            return 0.0, 0.0, True
        path = densify(path)            # simplified paths have vertices metres apart: "nearest vertex" can be behind
        i0 = int(np.argmin(np.linalg.norm(path - pos, axis=1)))
        ahead = path[i0:]
        dist = np.linalg.norm(ahead - pos, axis=1)
        far = np.flatnonzero(dist >= self.lookahead)
        target = ahead[far[0]] if len(far) else path[-1]
        dx, dy = target - pos
        err = float(np.arctan2(dy, dx) - state.yaw)
        err = (err + np.pi) % (2 * np.pi) - np.pi
        if abs(err) > self.turn_in_place:
            return 0.0, float(np.sign(err) * self.w_max), False
        vx = self.v_max * max(0.2, np.cos(err)) * min(1.0, d_goal / 0.4 + 0.3)
        wz = float(np.clip(2.0 * err, -self.w_max, self.w_max))
        return float(vx), wz, False


    def command_omni(self, state, path, vy_max=NAV_LIMITS.vy, v_back=NAV_LIMITS.vx / 2, can_turn=True):
        """(vx, vy, wz, done) for a robot that can walk sideways and backwards (the Go2).

        Like command(), but when the path is far off the heading the robot does not only turn on the spot: it
        walks towards the path's lookahead point in whatever body direction that is (backwards, sideways) while
        turning to face it. If the turn is refused (a gap narrower than the turning circle), the walking still
        goes through, so the robot backs / sidesteps out until it has room to turn.

        can_turn=False (no room to turn here: the caller checks the map): never turn; reverse straight back if the
        target is behind, otherwise walk towards it in the body frame. A Go2
        turning in a corridor narrower than its turning circle ends up diagonal with nose and tail at the guard gap
        (sim 2026-12-05: wedged at -46 deg in a 0.95 m corridor, every move refused)."""
        vx, wz, done = self.command(state, path)
        if done or vx != 0.0:
            return vx, 0.0, wz, done
        pos = state.position[:2]
        path = densify(path)
        i0 = int(np.argmin(np.linalg.norm(path - pos, axis=1)))
        ahead = path[i0:]
        dist = np.linalg.norm(ahead - pos, axis=1)
        far = np.flatnonzero(dist >= self.lookahead)
        target = ahead[far[0]] if len(far) else path[-1]
        dx, dy = target - pos
        err = float((np.arctan2(dy, dx) - state.yaw + np.pi) % (2 * np.pi) - np.pi)
        bx, by = np.cos(err), np.sin(err)                 # direction to the target in the body frame
        if not can_turn and bx < 0:
            # too tight to turn and the way on is behind: reverse straight along the body axis (the way it came
            # in). A diagonal step's sideways part hits the walls beside it (real dog 2026-12-05: stuck 60 s).
            return -float(v_back), 0.0, 0.0, False
        k = min(vy_max / max(abs(by), 1e-6), v_back / max(-bx, 1e-6) if bx < 0 else self.v_max)
        return float(k * bx), float(k * by), (wz if can_turn else 0.0), False


def turn_towards(state, target_xy, w_max=NAV_LIMITS.wz, tol=0.06):
    """(wz, done) to face a point."""
    dx, dy = np.asarray(target_xy) - state.position[:2]
    err = (np.arctan2(dy, dx) - state.yaw + np.pi) % (2 * np.pi) - np.pi
    if abs(err) < tol:
        return 0.0, True
    return float(np.clip(1.5 * err, -w_max, w_max)), False
