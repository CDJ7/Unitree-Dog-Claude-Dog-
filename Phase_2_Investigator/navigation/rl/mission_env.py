"""Whole-mission environment for distilling the crime dog's decision policy (navigation/mission_policy.py).

One step = one option (go to a frontier / a camera viewpoint / check a stain track / stop), executed fast in 2-D:
  * world: the sim scenes' floor maps (sim_env/build/maps, 5 cm cells) + 0-6 random clutter boxes; 3-7 pieces of
    tape (60 % floor, 40 % wall) and 3-10 red distractors (machine parts, stickers, clothing);
  * the dog's knowledge is built with the REAL code: navigation/occupancy.py fed simulated 360-deg LiDAR scans,
    navigation/coverage.py for what the camera has seen, analysis/tracks.py for stain tracks;
  * motion: the path is planned on the dog's map (as on the dog), walked against the TRUE map (unknown
    obstacles stop it), time = length / speed + turning + a per-option overhead, calibrated to the real runs;
  * camera: 86.5 deg field of view, line of sight on the true map; detection model fitted to runs
    20261202_170531 / _175007: reliable within 1.5 m, fading to 25 % at 3.5 m; position error that grows with
    range (+ a per-mark bias along the ray, as seen on the dog); similarity ~0.95 up close for tape, fading with
    range; distractors keep their own similarity (70 % clearly unlike, 30 % in between);
  * score of a finished mission (what the policy is distilled to maximise):
        10 x tape pieces confirmed - 8 x distractors confirmed - 15 x (1 - fraction of the room mapped)
        - 2 x minutes.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from analysis.tracks import Tracker
from navigation.coverage import CameraCoverage
from navigation.frontier import frontier_cells
from navigation.mission_policy import OptionConfig, featurize, global_state, make_options
from navigation.occupancy import OccupancyGrid
from navigation.planner import CostField, simplify
from navigation.rl.goal_env import ENVS, _map
from sim_env.interfaces import LidarScan

BODY_HALF_W = 0.18


@dataclass
class MissionConfig:
    envs: tuple = ENVS
    n_marks: tuple = (3, 7)
    wall_frac: float = 0.4
    n_false: tuple = (3, 10)
    max_boxes: int = 6
    speed: float = 0.25                # effective walking speed (m/s)
    turn_rate: float = 0.6             # rad/s
    overhead_s: float = 1.5            # per option: planning, accelerating, settling
    sense_every_m: float = 0.4
    lidar_rays: int = 180
    lidar_range: float = 6.0
    hfov_deg: float = 86.49
    cam_ahead: float = 0.28
    cam_range: float = 3.5
    floor_min_m: float = 0.6           # floor closer than this is below the image
    max_time: float = 600.0
    tight_radius: float = 0.29         # planning inflation (body half width + 10 cm guard gap)
    w_mark: float = 10.0
    w_false: float = 8.0
    w_map: float = 15.0
    w_minute: float = 2.0


class MissionEnv:
    def __init__(self, cfg: MissionConfig | None = None, opt_cfg: OptionConfig | None = None):
        self.cfg = cfg or MissionConfig()
        self.opt_cfg = opt_cfg or OptionConfig()

    # ------------------------------------------------------------------ world
    def reset(self, seed=None):
        cfg = self.cfg
        self.rng = rng = np.random.default_rng(seed)
        m = _map(cfg.envs[int(rng.integers(len(cfg.envs)))])
        self.map_name = m.name
        self.res, self.origin = m.res, m.origin
        for _ in range(100):
            blocked = m.blocked0.copy()
            free_cells = np.argwhere(~blocked)
            for _ in range(int(rng.integers(0, cfg.max_boxes + 1))):
                r, c = free_cells[rng.integers(len(free_cells))]
                hr, hc = (rng.uniform(0.1, 0.35, 2) / m.res).astype(int)
                blocked[max(r - hr, 0):r + hr + 1, max(c - hc, 0):c + hc + 1] = True
            clear = ndimage.distance_transform_edt(~blocked) * m.res
            ok = clear >= 0.45
            lab, n = ndimage.label(ok)
            if n == 0:
                continue
            big = lab == 1 + int(np.argmax(ndimage.sum(ok, lab, range(1, n + 1))))
            if big.sum() < 400:
                continue
            break
        self.blocked, self.clear = blocked, clear
        # where the body can be (connected to the start region): the part of the room to map
        walk = clear >= BODY_HALF_W + 0.02
        lab, _ = ndimage.label(walk)
        cells = np.argwhere(big)
        s = cells[rng.integers(len(cells))]
        self.room = lab == lab[s[0], s[1]]
        self.room_view = ndimage.binary_dilation(self.room, iterations=int(1.0 / m.res)) & ~blocked
        self.xy = self._xy(s)
        self.yaw = float(rng.uniform(-math.pi, math.pi))
        # tape and distractors
        self.marks = self._place(int(rng.integers(cfg.n_marks[0], cfg.n_marks[1] + 1)), cfg.wall_frac)
        self.false = self._place(int(rng.integers(cfg.n_false[0], cfg.n_false[1] + 1)), 0.6)
        self.false_sim = np.where(rng.random(len(self.false)) < 0.7, rng.uniform(0.0, 0.35, len(self.false)),
                                  rng.uniform(0.35, 0.75, len(self.false)))
        self.bias = rng.normal(0.0, 0.06, len(self.marks) + len(self.false))   # range-proportional bias
        # the dog's knowledge (real code)
        H, W = blocked.shape
        self.grid = OccupancyGrid(origin=self.origin, size=(W * m.res, H * m.res), res=m.res)
        self.cov = CameraCoverage(self.grid, hfov_deg=cfg.hfov_deg, max_range=2.0, floor_range=(0.75, 1.5))
        self.tracker = Tracker()
        self.t, self.frame, self.path_len, self.n_decisions, self.done = 0.0, 0, 0.0, 0, False
        self.blacklist = []
        for k in range(8):                                  # the look-around at the start
            self._sense(self.xy, self.yaw + k * math.pi / 4)
        self.t += 2 * math.pi / cfg.turn_rate
        self.grid.clear_disk(self.xy, 0.3)
        return self.observe()

    def _xy(self, rc):
        return self.origin + (np.array([rc[1], rc[0]]) + 0.5) * self.res

    def _place(self, n, wall_frac):
        """n objects: (xy, is_wall, los_xy). Floor: free, in the room, away from walls. Wall: on an obstacle
        face next to the room (seen from the free cell beside it)."""
        rng, out = self.rng, []
        floor_cells = np.argwhere(self.room & (self.clear >= 0.15))
        face = self.blocked & ndimage.binary_dilation(self.room_view, iterations=2)
        face_cells = np.argwhere(face)
        for _ in range(n):
            if rng.random() < wall_frac and len(face_cells):
                r, c = face_cells[rng.integers(len(face_cells))]
                nb = [(r + dr, c + dc) for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1))
                      if 0 <= r + dr < self.blocked.shape[0] and 0 <= c + dc < self.blocked.shape[1]
                      and not self.blocked[r + dr, c + dc]]
                if nb:
                    los = self._xy(nb[0])
                    out.append((self._xy((r, c)) * 0.5 + los * 0.5, True, los))
                    continue
            r, c = floor_cells[rng.integers(len(floor_cells))]
            xy = self._xy((r, c))
            out.append((xy, False, xy))
        return out

    # ----------------------------------------------------------------- sensing
    def _ray(self, xy, ang, max_r):
        """Distance to the first true obstacle along each ray (inf if none within max_r)."""
        step = self.res * 0.5
        t = np.arange(1, int(max_r / step)) * step
        pts = xy[None, None, :] + np.stack([np.cos(ang), np.sin(ang)], -1)[:, None, :] * t[None, :, None]
        ij = np.floor((pts - self.origin) / self.res).astype(int)
        r, c = ij[..., 1], ij[..., 0]
        ok = (r >= 0) & (r < self.blocked.shape[0]) & (c >= 0) & (c < self.blocked.shape[1])
        hit = np.zeros(r.shape, bool)
        hit[ok] = self.blocked[r[ok], c[ok]]
        hit |= ~ok
        first = np.where(hit.any(1), hit.argmax(1), -1)
        return np.where(first >= 0, t[np.maximum(first, 0)], np.inf)

    def _los(self, a, b):
        d = np.linalg.norm(b - a)
        if d < 1e-6:
            return True
        n = max(2, int(d / (self.res * 0.5)))
        pts = a[None] + (b - a)[None] * np.linspace(0, 1, n)[:-1, None]
        ij = np.floor((pts - self.origin) / self.res).astype(int)
        r, c = ij[:, 1], ij[:, 0]
        ok = (r >= 0) & (r < self.blocked.shape[0]) & (c >= 0) & (c < self.blocked.shape[1])
        return bool(ok.all() and not self.blocked[r, c][1:].any())

    def _sense(self, xy, yaw):
        cfg = self.cfg
        ang = np.linspace(-math.pi, math.pi, cfg.lidar_rays, endpoint=False)
        rng_ = self._ray(xy, ang, cfg.lidar_range).astype(np.float32)
        T = np.eye(4)
        T[:2, 3] = xy
        self.grid.update(LidarScan(self.t, rng_, -math.pi, 2 * math.pi / cfg.lidar_rays, 0.1, cfg.lidar_range,
                                   np.zeros((0, 3), np.float32), T), max_range=cfg.lidar_range)
        cam = xy + cfg.cam_ahead * np.array([math.cos(yaw), math.sin(yaw)])
        rr, cc, floor_ok = self.cov.visible(cam, yaw)
        occ = self.grid.occupied()[rr, cc]
        sel = occ | floor_ok
        self.cov.seen[rr[sel], cc[sel]] = True
        self.frame += 1
        half = math.radians(cfg.hfov_deg) / 2
        objs = [(i, o, None) for i, o in enumerate(self.marks)] + \
               [(len(self.marks) + j, o, float(self.false_sim[j])) for j, o in enumerate(self.false)]
        for k, (oxy, is_wall, los), fsim in objs:
            to = oxy - cam
            r = float(np.linalg.norm(to))
            if r > cfg.cam_range or (not is_wall and r < cfg.floor_min_m):
                continue
            if abs((math.atan2(to[1], to[0]) - yaw + math.pi) % (2 * math.pi) - math.pi) > half:
                continue
            p = 0.95 if r < 1.5 else 0.95 - 0.35 * (r - 1.5)
            if self.rng.random() > p or not self._los(cam, los):
                continue
            u = to / max(r, 1e-6)
            meas = oxy + u * self.bias[k] * r * r + self.rng.normal(0, 0.03 + 0.03 * r, 2)
            if fsim is None:
                sim = 0.95 if r < 1.5 else 0.95 - 0.2 * (r - 1.5)
                sim = float(np.clip(sim + self.rng.normal(0, 0.06), 0, 1))
            else:
                sim = float(np.clip(fsim + self.rng.normal(0, 0.05), 0, 1))
            self.tracker.add(self.frame, meas, cam, sim, payload=k)

    # ------------------------------------------------------------------ options
    def observe(self):
        """(options, global features) at this decision."""
        self.tracker.merge()
        self.field = CostField(self.grid, self.grid.costmap(robot_radius=self.cfg.tight_radius), self.xy)
        opts = make_options(self.grid, self.field, self.cov, self.tracker, self.xy, self.yaw, self.opt_cfg,
                            self.rng, self.blacklist)
        featurize(opts, self.xy, self.yaw)
        g = global_state(self.grid, self.cov, self.tracker, self.t, int(frontier_cells(self.grid).sum()))
        self.opts, self.g = opts, g
        return opts, g

    def step(self, k):
        """Execute option k. Returns (options, global feats, done)."""
        cfg = self.cfg
        o = self.opts[k]
        self.n_decisions += 1
        if o.kind == "stop" or self.t >= cfg.max_time:
            self.done = True
            return self.opts, self.g, True
        rc = self.grid.to_cell(o.goal)
        path = simplify(self.field.path_to((int(rc[0]), int(rc[1]))), spacing=0.1)
        ok = path is not None and len(path) >= 1
        self.t += cfg.overhead_s
        if ok:
            last_sense, heading, start = 0.0, self.yaw, self.xy.copy()
            for i in range(1, len(path)):
                p = path[i]
                ij = np.floor((p - self.origin) / self.res).astype(int)
                if self.clear[ij[1], ij[0]] < BODY_HALF_W and np.linalg.norm(p - start) > 0.35:
                    ok = False                                    # an obstacle the map did not show
                    break
                seg = p - self.xy
                d = float(np.linalg.norm(seg))
                if d > 1e-6:
                    h = math.atan2(seg[1], seg[0])
                    dh = abs((h - heading + math.pi) % (2 * math.pi) - math.pi)
                    self.t += d / cfg.speed + 0.5 * dh / cfg.turn_rate      # turns while walking
                    heading = h
                self.xy = p
                self.path_len += d
                last_sense += d
                if last_sense >= cfg.sense_every_m:
                    self._sense(self.xy, heading)
                    last_sense = 0.0
                if self.t >= cfg.max_time:
                    break
            self.yaw = heading
        if ok and o.look is not None and o.kind in ("view", "check"):
            to = o.look - self.xy
            h = math.atan2(to[1], to[0])
            self.t += abs((h - self.yaw + math.pi) % (2 * math.pi) - math.pi) / cfg.turn_rate
            self.yaw = h
            self._sense(self.xy, self.yaw)
            if o.kind == "check":
                self.t += 0.6
                self._sense(self.xy, self.yaw)
        else:
            self._sense(self.xy, self.yaw)
        if not ok or o.kind in ("frontier", "view"):
            self.blacklist.append(o.goal)                     # visited or unreachable: not offered again
        if o.kind == "check" and o.track is not None:
            o.track.checks = getattr(o.track, "checks", 0) + 1
        if self.t >= cfg.max_time:
            self.done = True
        self.observe()
        return self.opts, self.g, self.done

    # ------------------------------------------------------------------ score
    def outcome(self):
        cfg = self.cfg
        n_m = len(self.marks)
        conf_marks, conf_false = set(), 0
        found = set()
        for t in self.tracker.tracks:
            ids = [m[5] for m in t.members]
            k = max(set(ids), key=ids.count)
            if t.nearest <= 1.6 and k < n_m:
                found.add(k)
            if t.confirmed:
                if k < n_m and np.linalg.norm(t.xy - self.marks[k][0]) <= 0.5:
                    conf_marks.add(k)
                else:
                    conf_false += 1
        known = self.grid.free() | self.grid.occupied()
        map_frac = float((known & self.room).sum() / max(self.room.sum(), 1))
        score = (cfg.w_mark * len(conf_marks) - cfg.w_false * conf_false - cfg.w_map * (1 - map_frac)
                 - cfg.w_minute * self.t / 60.0)
        return {"score": score, "marks": n_m, "confirmed": len(conf_marks), "found_close": len(found),
                "false_confirmed": conf_false, "map_frac": map_frac, "minutes": self.t / 60.0,
                "decisions": self.n_decisions, "path_m": self.path_len}

    def clone(self):
        """A copy to try an option in (the planner's C state cannot be copied: it is rebuilt, same result)."""
        f, self.field = self.field, None
        try:
            e = copy.deepcopy(self)
        finally:
            self.field = f
        e.field = CostField(e.grid, e.grid.costmap(robot_radius=e.cfg.tight_radius), e.xy)
        return e
