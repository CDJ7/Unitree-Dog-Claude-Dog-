"""Run a trained GoalReachEnv policy (TD7) as the Navigator's local driver, in place of pure pursuit.

The observation is rebuilt from live data exactly as goal_env.py defines it: 24 LiDAR sectors from the planar
scan, the goal and a 1 m look-ahead point on the planner's path (body frame), body velocity, previous action,
the nearest floor stain found so far (POI map), and a bumped flag. The safety layer still filters every
command (Navigator.tick), so the policy can never drive into something the safety layer would stop.
"""
from __future__ import annotations

import numpy as np

from navigation.rl.goal_env import N_RAYS, GoalEnvConfig


class LearnedDriver:
    def __init__(self, policy_path, device="cpu", stains_fn=None, cfg: GoalEnvConfig | None = None):
        from navigation.rl.td7 import TD7Policy
        self.policy = TD7Policy(policy_path, device)
        self.cfg = cfg or GoalEnvConfig()
        self.lim = np.array(self.cfg.limits, float)
        self.stains_fn = stains_fn or (lambda: np.zeros((0, 3)))   # -> (N, 3) floor stains: x, y, radius
        self.last_a = np.zeros(3)
        self.goal_tol = 0.15

    def reset(self):
        self.last_a = np.zeros(3)

    def _lidar(self, scan):
        r = np.where(np.isfinite(scan.ranges), scan.ranges, self.cfg.lidar_range)
        ang = scan.angle_min + np.arange(len(r)) * scan.angle_increment
        out = np.full(N_RAYS, self.cfg.lidar_range)
        half = np.pi / N_RAYS / 2                                  # +-3.75 deg around each ray direction
        for k in range(N_RAYS):
            d = (ang - k * 2 * np.pi / N_RAYS + np.pi) % (2 * np.pi) - np.pi
            sel = np.abs(d) <= half
            if sel.any():
                out[k] = min(out[k], float(r[sel].min()))
        return np.clip(out, 0, self.cfg.lidar_range)

    @staticmethod
    def _lookahead(xy, path, dist):
        i0 = int(np.argmin(np.linalg.norm(path - xy, axis=1)))
        seg = np.linalg.norm(np.diff(path[i0:], axis=0), axis=1)
        acc = np.concatenate([[0.0], np.cumsum(seg)])
        j = int(np.searchsorted(acc, dist))
        return path[min(i0 + j, len(path) - 1)]

    def observation(self, st, path, scan, bumped):
        xy, yaw = np.asarray(st.position[:2], float), float(st.yaw)
        c, s = np.cos(-yaw), np.sin(-yaw)
        rot = np.array([[c, -s], [s, c]])
        gb = rot @ (path[-1] - xy)
        gd = float(np.linalg.norm(gb))
        la = self._lookahead(xy, path, self.cfg.lookahead_m) - xy
        ab = np.arctan2(la[1], la[0]) - yaw
        vb = rot @ np.asarray(st.lin_vel_world[:2], float)
        v = np.array([vb[0], vb[1], float(st.ang_vel_body[2])])
        stains = np.asarray(self.stains_fn(), float).reshape(-1, 3)
        if len(stains):
            d = np.hypot(stains[:, 0] - xy[0], stains[:, 1] - xy[1]) - stains[:, 2]
            i = int(np.argmin(d))
            a = np.arctan2(stains[i, 1] - xy[1], stains[i, 0] - xy[0]) - yaw
            so = [np.clip(d[i] / 2.0, 0, 1) * 2 - 1, np.sin(a), np.cos(a)]
        else:
            so = [1.0, 0.0, 1.0]
        o = np.concatenate([self._lidar(scan) / self.cfg.lidar_range * 2 - 1,
                            [min(gd / 5.0, 1) * 2 - 1, gb[1] / max(gd, 1e-6), gb[0] / max(gd, 1e-6)],
                            [np.sin(ab), np.cos(ab)], np.clip(v / self.lim, -1, 1), self.last_a, so,
                            [1.0 if bumped else -1.0]])
        return o.astype(np.float32)

    def command(self, st, path, scan, bumped=False):
        """(vx, vy, wz, done) in m/s and rad/s, body frame."""
        if np.linalg.norm(path[-1] - st.position[:2]) <= self.goal_tol:
            return 0.0, 0.0, 0.0, True
        a = np.clip(np.asarray(self.policy(self.observation(st, path, scan, bumped)), float), -1, 1)
        self.last_a = a
        cmd = a * self.lim
        if cmd[0] < 0:
            cmd[0] /= 2                                              # backward at half speed, as in training
        return float(cmd[0]), float(cmd[1]), float(cmd[2]), False
