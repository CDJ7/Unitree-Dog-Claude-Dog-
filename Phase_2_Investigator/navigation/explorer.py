"""Autonomous navigation on the simulated Go2: map, plan, follow, explore, log collisions.

    nav = Navigator(sim)
    report = nav.explore(max_time=400)          # frontier exploration until no frontiers remain
    nav.go_to((x, y))                           # plan + drive to a point

Control loop at 10 Hz (simulation time): LiDAR -> occupancy grid + safety
layer; global path replanned every 1.5 s (or when blocked); pure pursuit ->
safety filter -> cmd_vel (navigation/velocity.py, 0.3 m/s, 0.5 rad/s). If the
robot makes no progress for `stuck_s`, it backs off and the goal is
blacklisted. Every contact between the robot and anything but the floor is
logged as a collision (none are expected).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from navigation.frontier import choose_frontier
from navigation.local import PurePursuit, SafetyLayer
from navigation.occupancy import OccupancyGrid
from navigation.planner import CostField, nearest_reachable, simplify
from navigation.velocity import NAV_LIMITS, SimVelocity

DT = 0.1
ROBOT_RADIUS = 0.32          # preferred planning inflation (m): keeps the robot in open space
TIGHT_RADIUS = 0.24          # fallback when nothing else connects: 0.48 m gaps are passable


@dataclass
class CollisionEvent:
    t: float
    robot_geom: str
    other: str
    position: list


@dataclass
class NavLog:
    path: list = field(default_factory=list)                 # [(t, x, y, yaw)]
    collisions: list = field(default_factory=list)
    goals: list = field(default_factory=list)                # [(t, kind, x, y, result)]
    safety_stops: int = 0


class Navigator:
    def __init__(self, sim, grid=None, robot_radius=ROBOT_RADIUS, on_tick=None, verbose=True, tight_radius=TIGHT_RADIUS,
                 safety=None, holonomic=False, limits=None):
        self.sim = sim
        self.limits = limits or NAV_LIMITS
        self.vel = SimVelocity(sim, self.limits)
        self.safety = safety or SafetyLayer()
        self.tight_radius = tight_radius
        # room needed to turn on the spot without ending diagonal and wedged in a corridor: the body's half
        # diagonal plus the guard gap (the tight radius is half width + gap + 1 cm)
        sc = self.safety.cfg
        self.turn_room = float(np.hypot(sc.half_length, sc.half_width) + max(tight_radius - sc.half_width - 0.01, 0.05))
        self._turn_anyway = []                   # spots where reversing without turning got stuck
        self.follower = PurePursuit(v_max=self.limits.vx, w_max=self.limits.wz)
        self.holonomic = holonomic               # walk sideways / backwards along the path (the real Go2)
        self.driver = None                       # optional learned local driver (navigation/rl/driver.py)
        st = sim.state()
        if grid is None:
            grid = OccupancyGrid(origin=st.position[:2] - np.array([7.0, 5.0]), size=(14.0, 10.0))
        self.grid = grid
        self.grid.clear_disk(st.position[:2], 0.3)
        self.robot_radius = robot_radius
        self.log = NavLog()
        self.on_tick = list(on_tick or [])
        self.verbose = verbose
        self._contacts = set()
        from navigation.coverage import CameraCoverage
        self.coverage = CameraCoverage(self.grid)
        self.blacklist = []
        self._dist = None
        self.scan = None
        self.tick(0, 0, 0)

    # ------------------------------------------------------------ basic loop
    def say(self, *a):
        if self.verbose:
            print(f"[nav t={self.sim.time:6.1f}s]", *a, flush=True)

    def tick(self, vx, vy, wz, safe=True):
        """Sense, filter the command, act for DT seconds."""
        self.scan = self.sim.lidar()
        self.grid.update(self.scan)
        self.safety.observe(self.scan)
        st = self.sim.state()
        self._k = getattr(self, "_k", 0) + 1
        if self._k % 2 == 0:                    # depth camera at 5 Hz: low obstacles close in front
            self.grid.add_low_points(self.sim.depth_points(), st.position[:2])
        if safe:
            near = self.grid.occupied_points_near(st.position[:2], 1.2)
            vx2, vy2, wz2 = self.safety.filter(st, vx, vy, wz, map_points=near)
            if (vx2, vy2, wz2) != (vx, vy, wz) and (abs(vx) > 0.05 or abs(wz) > 0.05):
                self.log.safety_stops += int(abs(vx2) < 1e-6 and abs(vx) > 0.05)
            vx, vy, wz = vx2, vy2, wz2
        if abs(vx) + abs(vy) + abs(wz) < 1e-6:
            self.vel.stop()
        else:
            self.vel.send(vx, vy, wz)
            if "turn" in getattr(self.sim, "blocked", ()):
                # the real dog's LiDAR guard refused the turn (body would come within 10 cm): same recovery as
                # when the safety layer itself blocks it (go_to: a short collision-free move after 1 s)
                self.safety.turn_blocked = True
        self.sim.step(DT)
        self._check_contacts()
        self.coverage.update(self.sim)
        st = self.sim.state()
        self.log.path.append((st.t, float(st.position[0]), float(st.position[1]), float(st.yaw)))
        for cb in self.on_tick:
            cb(self)
        return st

    def _check_contacts(self):
        now = set()
        for c in self.sim.contacts():
            other = c.other_geom if c.other_body == "world" else c.other_body
            key = (c.robot_geom, other)
            now.add(key)
            if key not in self._contacts:
                self.log.collisions.append(CollisionEvent(c.t, c.robot_geom, other,
                                                          np.round(c.position, 3).tolist()))
                self.say(f"COLLISION {c.robot_geom} <-> {other} at {np.round(c.position, 2).tolist()}")
        self._contacts = now

    def hold(self, seconds):
        for _ in range(int(round(seconds / DT))):
            self.tick(0, 0, 0)

    # ----------------------------------------------------------- go to point
    def field(self, radius=None):
        cost = self.grid.costmap(robot_radius=radius or self.robot_radius)
        return CostField(self.grid, cost, self.sim.state().position[:2])

    def room_to_turn(self, xy):
        """May the dog turn on the spot here? Not in a corridor narrower than its turning circle (it would end
        diagonal, nose and tail at the guard gap: sim 2026-12-05), but yes beside a single obstacle (real dog
        2026-12-05: refusing to turn 0.33 m from one obstacle kept it stuck), and yes where walking straight back
        has already failed."""
        xy = np.asarray(xy, float)[:2]
        d = self._clear_at(xy)
        if d >= self.turn_room or any(np.linalg.norm(xy - q) < 0.5 for q in self._turn_anyway):
            return True
        pts = self.grid.occupied_points_near(xy, 2 * self.turn_room)
        if pts is None or len(pts) == 0:
            return True
        v = np.asarray(pts, float)[:, :2] - xy
        r = np.linalg.norm(v, axis=1)
        n = v[int(np.argmin(r))] / max(float(r.min()), 1e-6)     # towards the nearest obstacle
        along = v @ n
        across = np.abs(v @ np.array([-n[1], n[0]]))
        opp = -along[(along < 0) & (across < 0.35)]               # the other side, within a body length
        width = float(r.min()) + (float(opp.min()) if len(opp) else np.inf)
        return width >= 2 * self.turn_room

    def _clear_at(self, xy):
        r, c = self.grid.to_cell(xy)
        if self._dist is None or not self.grid.inside(r, c):
            return 9.0
        return float(self._dist[r, c])

    def plan(self, goal_xy, tol=0.6):
        """Path to goal_xy: through open space if possible, else through tight gaps."""
        self._dist = self.grid.obstacle_distance()
        for radius in (self.robot_radius, self.tight_radius):
            f = self.field(radius)
            rc = nearest_reachable(f, goal_xy, max_radius=tol)
            if rc is not None:
                return simplify(f.path_to(rc))
        return None

    def go_to(self, goal_xy, timeout=90.0, tol=0.6, replan_s=1.5, stuck_s=8.0, final_tol=0.15):
        """Drive to goal_xy (or the nearest reachable point within tol). True on arrival."""
        goal_xy = np.asarray(goal_xy, float)
        t0 = self.sim.time
        path = self.plan(goal_xy, tol)
        if path is None:
            self.say(f"no path to {goal_xy.round(2).tolist()}")
            return False
        self.follower.goal_tol = final_tol
        if self.driver is not None:
            self.driver.goal_tol = final_tol
            self.driver.reset()
        n_coll = len(self.log.collisions)
        last_plan = self.sim.time
        best, best_t = np.inf, self.sim.time
        blocked_since, recoveries = None, 0
        while self.sim.time - t0 < timeout:
            st = self.sim.state()
            d = float(np.linalg.norm(path[-1] - st.position[:2]))
            if d < best - 0.05:
                best, best_t = d, self.sim.time
            if self.safety.turn_blocked:
                blocked_since = blocked_since or self.sim.time
                # (walking omnidirectionally, a refused turn is fine as long as the robot still gets closer)
                if self.sim.time - blocked_since > 1.0 and recoveries < 8 and \
                        (not self.holonomic or self.sim.time - best_t > 2.0):
                    # cannot turn on the spot: a short collision-free arc (three-point turn)
                    tgt = path[min(len(path) - 1, 3)]
                    err = (np.arctan2(tgt[1] - st.position[1], tgt[0] - st.position[0]) - st.yaw + np.pi) \
                        % (2 * np.pi) - np.pi
                    near = self.grid.occupied_points_near(st.position[:2], 1.2)
                    man = self.safety.free_maneuver(st, err, near, allowed=getattr(self.sim, "guard_allows", None))
                    if man is not None:
                        for _ in range(8):
                            self.tick(*man)
                    recoveries += 1
                    blocked_since = None
                    best_t = self.sim.time
                    continue
            else:
                blocked_since = None
            if self.sim.time - best_t > stuck_s:
                sl = self.safety.last
                self.say(f"stuck at {np.round(st.position[:2], 2).tolist()} yaw {np.degrees(st.yaw):.0f} "
                         f"(goal {np.round(path[-1], 2).tolist()}, {d:.2f} m; front {sl['front']:.2f} "
                         f"rear {sl['rear']:.2f} nearest {sl['nearest']:.2f}, turn blocked "
                         f"{self.safety.turn_blocked}): backing off")
                p0 = st.position[:2].copy()
                if self.holonomic and not self.room_to_turn(p0):
                    self._turn_anyway.append(p0)    # walking without turning failed here: turn next time
                self.back_off()
                if np.linalg.norm(self.sim.state().position[:2] - p0) < 0.05:
                    self.escape(path)               # could not back out (rear blocked): safe sideways/forward steps
                return False
            if self.sim.time - last_plan > replan_s:
                p = self.plan(goal_xy, tol)
                if p is None:
                    self.say("goal became unreachable")
                    return False
                path, last_plan = p, self.sim.time
            vy = 0.0
            if self.driver is not None:
                bumped = len(self.log.collisions) > n_coll
                n_coll = len(self.log.collisions)
                vx, vy, wz, done = self.driver.command(st, path, self.scan, bumped)
            elif self.holonomic:
                room = self.room_to_turn(st.position[:2])
                vx, vy, wz, done = self.follower.command_omni(st, path, vy_max=self.limits.vy,
                                                              v_back=self.limits.vx / 2, can_turn=room)
                if self._clear_at(st.position[:2]) < 0.40:
                    vx, vy = vx * 0.5, vy * 0.5
            else:
                vx, wz, done = self.follower.command(st, path)
                if self._clear_at(st.position[:2]) < 0.40:
                    vx *= 0.5                   # tight spot: half speed for accurate tracking
            if not done and self.safety.last["limited"] and d < 0.45:
                done = True                     # as close as the safety layer allows
            if done:
                self.tick(0, 0, 0)
                return True
            self.tick(vx, vy, wz)
        self.say("go_to timed out")
        return False

    def escape(self, path, tries=5):
        """Boxed in with the rear blocked: up to `tries` short moves the safety filter allows (free_maneuver),
        turning toward the path where possible. Used after back_off() could not move the robot."""
        for _ in range(tries):
            st = self.sim.state()
            tgt = path[min(len(path) - 1, 3)]
            err = (np.arctan2(tgt[1] - st.position[1], tgt[0] - st.position[0]) - st.yaw + np.pi) % (2 * np.pi) - np.pi
            man = self.safety.free_maneuver(st, err, self.grid.occupied_points_near(st.position[:2], 1.2),
                                            allowed=getattr(self.sim, "guard_allows", None))
            if man is None:
                self.say("boxed in: no safe move")
                return False
            for _ in range(8):
                self.tick(*man)
            if not self.safety.turn_blocked:
                return True
        return False

    def back_off(self, distance=0.6, timeout=8.0):
        """Reverse out the way the robot came: steer the rear along its own recent path."""
        hist = np.array([(x, y) for _, x, y, _ in self.log.path[::-1]])
        if len(hist) < 2:
            return
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(hist, axis=0), axis=1))]
        trail = hist[(d > 0.05) & (d < distance)]
        t0 = self.sim.time
        for target in trail[::3]:
            while self.sim.time - t0 < timeout:
                st = self.sim.state()
                to = target - st.position[:2]
                if np.linalg.norm(to) < 0.08:
                    break
                back_yaw = st.yaw + np.pi
                err = (np.arctan2(to[1], to[0]) - back_yaw + np.pi) % (2 * np.pi) - np.pi
                self.tick(-0.12, 0, float(np.clip(1.5 * err, -0.4, 0.4)))
                if self.safety.last["rear"] < self.safety.cfg.stop_dist + 0.02:
                    break
        self.tick(0, 0, 0)

    def turn_to(self, target_xy, timeout=12.0):
        from navigation.local import turn_towards
        t0 = self.sim.time
        while self.sim.time - t0 < timeout:
            st = self.sim.state()
            wz, done = turn_towards(st, target_xy, w_max=self.limits.wz)
            if done:
                self.tick(0, 0, 0)
                return True
            self.tick(0, 0, wz)
        return False

    # ------------------------------------------------------------- explore
    def explore(self, max_time=400.0, spin_first=True):
        """Frontier exploration until no reachable frontier remains or time runs out."""
        t0, wall0 = self.sim.time, time.time()
        if spin_first:                          # look around before the first plan
            for _ in range(int(2 * np.pi / NAV_LIMITS.wz / DT)):
                self.tick(0, 0, NAV_LIMITS.wz)
        n_goals = 0
        while self.sim.time - t0 < max_time:
            f = self.field()
            pick = choose_frontier(self.grid, f, self.blacklist, min_clear=0.50)
            if pick is None:
                self.say("no reachable frontiers left: exploration complete")
                break
            goal, gxy, _ = pick
            n_goals += 1
            self.say(f"frontier goal {n_goals}: {np.round(gxy, 2).tolist()}")
            ok = self.go_to(gxy, timeout=60.0, tol=0.3, final_tol=0.25)
            self.log.goals.append((self.sim.time, "frontier", float(gxy[0]), float(gxy[1]), bool(ok)))
            # never pick the same goal twice: if its frontier is still there after a visit,
            # it cannot be observed from the floor (under furniture, behind thin geometry)
            self.blacklist.append(gxy)
        self.tick(0, 0, 0)
        return self.report(t0, wall0)

    def patrol(self, max_time=300.0, max_viewpoints=25):
        from navigation.coverage import patrol
        return patrol(self, self.coverage, max_time=max_time, max_viewpoints=max_viewpoints)

    def report(self, t0=0.0, wall0=None):
        path = np.array([(x, y) for _, x, y, _ in self.log.path])
        length = float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1))) if len(path) > 1 else 0.0
        return {
            "sim_time_s": round(self.sim.time - t0, 1),
            "wall_time_s": round(time.time() - wall0, 1) if wall0 else None,
            "path_length_m": round(length, 2),
            "known_free_m2": round(float(self.grid.free().sum()) * self.grid.res ** 2, 2),
            "camera_coverage": self.coverage.coverage(),
            "collisions": [vars(c) for c in self.log.collisions],
            "n_collisions": len(self.log.collisions),
            "safety_stops": self.log.safety_stops,
            "goals": self.log.goals,
        }
