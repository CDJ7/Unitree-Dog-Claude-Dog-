"""Goal-reaching environment for the crime dog's learned local driver (trained with TD7 on the GPU).

Hybrid navigation: the frontier explorer / coverage patrol picks WHERE to go and the planner gives a path;
this policy does the local driving along it: around obstacles with the Go2's real body, without stepping on
floor stains (preserving evidence), smoothly within the explorer's speed limits. The safety layer stays the
last word when it is deployed.

Fast 2-D twin, built on the same floor maps as the sim scenes (sim_env/build/maps/<env>.npz, 5 cm cells):
  * body: the Go2's 0.70 x 0.32 m rectangle, exact rotated-footprint collision test (as Test2/q3_rl);
  * motion: body-frame (vx, vy, wz) command -> first-order lag -> integration, 0.2 s decisions, 4 sub-steps;
    limits = navigation.velocity.NAV_LIMITS (0.3 m/s forward, 0.15 back/side, 0.5 rad/s);
  * sensing: 24 LiDAR rays over 360 deg to 3 m;
  * task: reach a goal 1.5-5 m away (geodesic). The observation includes a look-ahead point 1 m along the
    shortest path, as the planner's path gives it in deployment;
  * domain randomisation: environment, 0-4 extra boxes, 0-6 floor stains (no-step zones), start and goal,
    velocity lag, speed gain, action and LiDAR noise.

Observation (39 values in [-1, 1]): 24 LiDAR ranges; goal distance, sin, cos (body frame); look-ahead sin,
cos; body velocity (3); previous action (3); nearest floor stain edge distance, sin, cos; bumped flag.
Action: (vx, vy, wz) in [-1, 1]^3.
Reward: 2 x geodesic progress (m) - 0.5 collision - 1 per step with the body on a stain - 0.01 time
+ 10 on arrival (within 0.3 m) ; -10 and end after 25 consecutive colliding steps; 300-step time limit.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from scipy import ndimage

MAPS = Path(__file__).resolve().parents[2] / "sim_env/build/maps"
ENVS = ("csi_simple_room", "scenesmith_house_185", "scenesmith_house_186")
N_RAYS = 24
N_OBS = N_RAYS + 3 + 2 + 3 + 3 + 3 + 1


@dataclass
class GoalEnvConfig:
    envs: tuple = ENVS
    body: tuple = (0.70, 0.32)          # Go2 footprint, m
    limits: tuple = (0.30, 0.15, 0.50)  # NAV_LIMITS: forward (back = half), side, turn
    dt: float = 0.2
    substeps: int = 4
    lag: tuple = (0.15, 0.35)           # velocity time constant range, s
    gain: tuple = (0.85, 1.10)
    act_noise: float = 0.03
    lidar_range: float = 3.0
    lidar_noise: float = 0.02
    goal_dist: tuple = (1.5, 5.0)       # geodesic
    lookahead_m: float = 1.0
    arrive_m: float = 0.30
    max_boxes: int = 4
    max_stains: int = 6
    stain_r: tuple = (0.10, 0.40)
    stain_margin: float = 0.12          # body counts as on the stain within this of its edge
    max_steps: int = 300
    severe_steps: int = 25
    w_progress: float = 2.0
    w_collision: float = 0.5
    w_stain: float = 1.0
    w_time: float = 0.01
    w_arrive: float = 10.0
    w_severe: float = 10.0

    def to_dict(self):
        return asdict(self)


class _Map:
    def __init__(self, env):
        z = np.load(MAPS / f"{env}.npz")
        self.name = env
        self.blocked0 = ~z["free"]
        self.origin = np.asarray(z["origin"], float)
        self.res = float(z["res"])
        self.H, self.W = self.blocked0.shape


_MAPS = {}


def _map(env):
    if env not in _MAPS:
        _MAPS[env] = _Map(env)
    return _MAPS[env]


class GoalReachEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg: GoalEnvConfig | None = None, randomize=True):
        self.cfg = cfg or GoalEnvConfig()
        self.randomize = randomize
        self.observation_space = spaces.Box(-1.0, 1.0, (N_OBS,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (3,), np.float32)
        L, Wd = self.cfg.body
        e = np.linspace(-L / 2, L / 2, 15)
        s = np.linspace(-Wd / 2, Wd / 2, 7)
        self.body_pts = np.unique(np.vstack([np.column_stack((e, np.full_like(e, -Wd / 2))),
                                             np.column_stack((e, np.full_like(e, Wd / 2))),
                                             np.column_stack((np.full_like(s, -L / 2), s)),
                                             np.column_stack((np.full_like(s, L / 2), s))]), axis=0)
        self.ray_angles = np.arange(N_RAYS) * 2 * np.pi / N_RAYS
        self.ray_steps = np.arange(0.05, self.cfg.lidar_range + 1e-9, 0.05)
        self.lim = np.array(self.cfg.limits, float)

    # ---------------------------------------------------------------- geometry
    def _cells(self, p):
        ij = np.floor((p - self.m.origin) / self.m.res).astype(int)
        return ij[..., 1], ij[..., 0]

    def _fits(self, xy, yaw):
        c, s = np.cos(yaw), np.sin(yaw)
        p = xy[None] + self.body_pts @ np.array([[c, s], [-s, c]])
        r, cc = self._cells(p)
        if (r < 0).any() or (r >= self.m.H).any() or (cc < 0).any() or (cc >= self.m.W).any():
            return False
        return not self.blocked[r, cc].any()

    def _lidar(self):
        ang = self.yaw + self.ray_angles
        p = self.xy[None, None] + self.ray_steps[None, :, None] * np.stack([np.cos(ang), np.sin(ang)], -1)[:, None]
        r, c = self._cells(p)
        out = (r < 0) | (r >= self.m.H) | (c < 0) | (c >= self.m.W)
        hit = out | self.blocked[np.clip(r, 0, self.m.H - 1), np.clip(c, 0, self.m.W - 1)]
        rng = np.where(hit.any(1), self.ray_steps[hit.argmax(1)], self.cfg.lidar_range)
        if self.randomize:
            rng = rng + self.np_random.normal(0, self.cfg.lidar_noise, rng.shape)
        return np.clip(rng, 0, self.cfg.lidar_range)

    def _field_at(self, xy):
        r, c = self._cells(np.asarray(xy, float))
        if not (0 <= r < self.m.H and 0 <= c < self.m.W):
            return np.inf
        return float(self.field[r, c])

    def _lookahead(self):
        """Point ~lookahead_m along the shortest path to the goal (steepest descent on the distance field)."""
        r, c = self._cells(self.xy)
        r, c = int(np.clip(r, 0, self.m.H - 1)), int(np.clip(c, 0, self.m.W - 1))
        steps = int(self.cfg.lookahead_m / self.m.res)
        for _ in range(steps):
            r0, r1, c0, c1 = max(r - 1, 0), min(r + 2, self.m.H), max(c - 1, 0), min(c + 2, self.m.W)
            win = self.field[r0:r1, c0:c1]
            k = np.unravel_index(np.argmin(win), win.shape)
            nr, nc = r0 + k[0], c0 + k[1]
            if self.field[nr, nc] >= self.field[r, c]:
                break
            r, c = nr, nc
        p = self.m.origin + (np.array([c, r]) + 0.5) * self.m.res
        return self.goal if np.linalg.norm(p - self.xy) < 0.05 else p

    def _on_stain(self):
        if not len(self.stains):
            return False
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        p = self.xy[None] + self.body_pts @ np.array([[c, s], [-s, c]])
        d = np.hypot(p[:, None, 0] - self.stains[None, :, 0], p[:, None, 1] - self.stains[None, :, 1])
        return bool((d <= self.stains[None, :, 2] + self.cfg.stain_margin).any())

    def _stain_obs(self):
        if not len(self.stains):
            return np.array([1.0, 0.0, 1.0])
        d = np.hypot(self.stains[:, 0] - self.xy[0], self.stains[:, 1] - self.xy[1]) - self.stains[:, 2]
        i = int(np.argmin(d))
        a = np.arctan2(self.stains[i, 1] - self.xy[1], self.stains[i, 0] - self.xy[0]) - self.yaw
        return np.array([np.clip(d[i] / 2.0, 0, 1) * 2 - 1, np.sin(a), np.cos(a)])

    # ---------------------------------------------------------------- episode
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng, cfg = self.np_random, self.cfg
        self.m = _map(cfg.envs[int(rng.integers(len(cfg.envs)))])
        for _ in range(200):
            self.blocked = self.m.blocked0.copy()
            free_cells = np.argwhere(~self.blocked)
            for _ in range(int(rng.integers(0, cfg.max_boxes + 1))):          # extra obstacles
                r, c = free_cells[rng.integers(len(free_cells))]
                hr, hc = (rng.uniform(0.1, 0.3, 2) / self.m.res).astype(int)
                self.blocked[max(r - hr, 0):r + hr + 1, max(c - hc, 0):c + hc + 1] = True
            clear = ndimage.distance_transform_edt(~self.blocked) * self.m.res
            ok = clear >= cfg.body[0] / 2 + 0.05                                 # can turn on the spot
            lab, n = ndimage.label(ok)
            if n == 0:
                continue
            big = lab == 1 + int(np.argmax(ndimage.sum(ok, lab, range(1, n + 1))))
            cells = np.argwhere(big)
            if len(cells) < 50:
                continue
            g = cells[rng.integers(len(cells))]
            self.goal = self.m.origin + (g[::-1] + 0.5) * self.m.res
            from skimage.graph import MCP_Geometric
            trav = clear >= cfg.body[1] / 2 + 0.02                              # body fits lengthwise
            cost = np.where(trav, 1.0 + 0.5 * np.clip(0.5 - clear, 0, None), np.inf)
            self.field, _ = MCP_Geometric(cost).find_costs([tuple(g)])
            self.field = self.field * self.m.res
            dist = self.field[cells[:, 0], cells[:, 1]]
            cand = cells[(dist >= cfg.goal_dist[0]) & (dist <= cfg.goal_dist[1])]
            if len(cand) == 0:
                continue
            s = cand[rng.integers(len(cand))]
            self.xy = self.m.origin + (s[::-1] + 0.5) * self.m.res
            self.yaw = float(rng.uniform(-np.pi, np.pi))
            if self._fits(self.xy, self.yaw):
                break
        ns = int(rng.integers(0, cfg.max_stains + 1)) if self.randomize else 0
        st = []
        for _ in range(ns):                       # stains on free floor, not on the start or the goal
            r, c = free_cells[rng.integers(len(free_cells))]
            p = self.m.origin + (np.array([c, r]) + 0.5) * self.m.res
            rad = rng.uniform(*cfg.stain_r)
            if min(np.linalg.norm(p - self.xy), np.linalg.norm(p - self.goal)) > rad + 0.6:
                st.append((*p, rad))
        self.stains = np.array(st).reshape(-1, 3)
        self.tau = rng.uniform(*cfg.lag) if self.randomize else np.mean(cfg.lag)
        self.gain = rng.uniform(*cfg.gain) if self.randomize else 1.0
        self.v = np.zeros(3)
        self.last_a = np.zeros(3)
        self.bumped = False
        self.t, self.coll_run = 0, 0
        self.d = self._field_at(self.xy)
        self.stats = {"collisions": 0, "stain_steps": 0, "path_m": 0.0}
        return self._obs(), self._info()

    def _obs(self):
        rel = self.goal - self.xy
        c, s = np.cos(-self.yaw), np.sin(-self.yaw)
        gb = np.array([c * rel[0] - s * rel[1], s * rel[0] + c * rel[1]])
        la = self._lookahead() - self.xy
        ab = np.arctan2(la[1], la[0]) - self.yaw
        gd = np.linalg.norm(gb)
        o = np.concatenate([self._lidar() / self.cfg.lidar_range * 2 - 1,
                            [min(gd / 5.0, 1) * 2 - 1, gb[1] / max(gd, 1e-6), gb[0] / max(gd, 1e-6)],
                            [np.sin(ab), np.cos(ab)],
                            np.clip(self.v / self.lim, -1, 1), self.last_a, self._stain_obs(),
                            [1.0 if self.bumped else -1.0]])
        return o.astype(np.float32)

    def _info(self):
        return {"env": self.m.name, "goal_dist": self.d, **self.stats}

    def step(self, action):
        cfg = self.cfg
        a = np.clip(np.asarray(action, float), -1, 1)
        lim = self.lim.copy()
        cmd = a * lim * self.gain
        cmd[0] = cmd[0] if cmd[0] >= 0 else cmd[0] / 2                     # backward at half speed
        if self.randomize:
            cmd = cmd + self.np_random.normal(0, cfg.act_noise, 3) * lim
        h = cfg.dt / cfg.substeps
        alpha = 1 - np.exp(-h / self.tau)
        collided = False
        for _ in range(cfg.substeps):
            self.v += (cmd - self.v) * alpha
            c, s = np.cos(self.yaw), np.sin(self.yaw)
            nxt = self.xy + h * np.array([c * self.v[0] - s * self.v[1], s * self.v[0] + c * self.v[1]])
            nyaw = (self.yaw + h * self.v[2] + np.pi) % (2 * np.pi) - np.pi
            if self._fits(nxt, nyaw):
                pass
            elif self._fits(self.xy, nyaw):
                nxt, collided = self.xy, True
                self.v[:2] = 0
            elif self._fits(nxt, self.yaw):
                nyaw, collided = self.yaw, True
                self.v[2] = 0
            else:
                nxt, nyaw, collided = self.xy, self.yaw, True
                self.v[:] = 0
            self.stats["path_m"] += float(np.linalg.norm(nxt - self.xy))
            self.xy, self.yaw = nxt, nyaw
        self.t += 1
        d = self._field_at(self.xy)
        progress = np.clip(self.d - d, -0.5, 0.5) if np.isfinite(d) and np.isfinite(self.d) else 0.0
        self.d = d
        on = self._on_stain()
        arrived = bool(np.linalg.norm(self.goal - self.xy) <= cfg.arrive_m)
        self.coll_run = self.coll_run + 1 if collided else 0
        severe = self.coll_run >= cfg.severe_steps
        self.stats["collisions"] += int(collided)
        self.stats["stain_steps"] += int(on)
        r = (cfg.w_progress * progress - cfg.w_collision * collided - cfg.w_stain * on - cfg.w_time
             + cfg.w_arrive * arrived - cfg.w_severe * severe)
        self.bumped, self.last_a = collided, a
        info = self._info()
        info.update(arrived=arrived, severe=severe, collided=collided, on_stain=on)
        trunc = (not arrived) and (not severe) and self.t >= cfg.max_steps
        return self._obs(), float(r), arrived or severe, trunc, info
