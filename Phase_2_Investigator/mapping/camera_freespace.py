"""Camera check on the LiDAR map: where the front camera sees open floor, the map is free; where it sees the floor
end at the same distance as a LiDAR wall, the wall is confirmed.

    cfs = CameraFreeSpace()
    cfs.update(grid, frame)          # frame: interfaces.CameraFrame (rgb, K, T_world_cam); call a few times a second

Why (real dog, 2026-12-05): the LiDAR map closed the room in with thick "walls" 3-4 m out. The voxel map is sparse at
range and each return is spread +-2 deg, so a far opening or open floor can be drawn as wall, and exploration then
stops. The camera sees that floor.

How, per image column (every `col_step` px):
- the column must start on floor (like the patch straight in front of the dog). Walking up it, a pixel continues the
  floor while its Lab colour stays within `tol` of the floor just below it (red counts as floor: vinyl lies flat on
  it); the floor ends at the first run of `min_run` other pixels. Its distance comes from the floor plane (camera
  height and pitch: z = 0 is the floor);
- cells along that ray up to `margin` short of the floor's end get free evidence (`free_delta`) and are counted
  (grid.cam_free). A cell seen as open floor `veto_n` times, where the camera never saw the floor end
  (grid.cam_end), is free in the planning map whatever the LiDAR says (grid.cam_veto): the LiDAR re-marks its cells
  10 times a second, faster than free evidence alone could clear a phantom wall. A real wall is never seen
  through, so it is never vetoed. Columns that run up a floor-coloured vertical surface (end near the horizon) are
  dropped, and thin spikes are cut to their neighbours' distance (median of 5);
- where the floor ends within `confirm_m` of a cell the LiDAR already marks occupied, that cell gets `occ_delta`:
  the camera confirms the wall. The camera never creates a wall by itself (a shadow or a rug edge would).

It only changes the planning map. The 10 cm LiDAR guard on the dog uses the raw LiDAR and is not affected.
"""
from __future__ import annotations

import numpy as np


class CameraFreeSpace:
    def __init__(self, col_step=8, tol=14.0, min_run=6, max_range=4.0, margin=0.15, free_delta=-0.5,
                 occ_delta=0.3, confirm_m=0.25, ref_rows=(0.90, 0.98), ref_cols=(0.40, 0.60), veto_n=3):
        self.col_step, self.tol, self.min_run = col_step, tol, min_run
        self.max_range, self.margin = max_range, margin
        self.free_delta, self.occ_delta, self.confirm_m = free_delta, occ_delta, confirm_m
        self.ref_rows, self.ref_cols, self.veto_n = ref_rows, ref_cols, veto_n
        self.frames = self.cleared = self.confirmed = 0

    def floor_ends(self, rgb):
        """Per sampled column: (u, v) of the floor's far end, or v = -1 where the column does not start on floor.
        Walks up all sampled columns at once; a pixel continues the floor if its Lab colour is within `tol` of the
        running mean of the floor just below it (the far floor is brighter under the lights: a fixed reference
        stopped at the glare), or if it is red (vinyl lies flat on the floor)."""
        import cv2
        H, W = rgb.shape[:2]
        us = np.arange(self.col_step // 2, W, self.col_step)
        small = cv2.GaussianBlur(rgb, (7, 7), 0)
        lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)[:, us]          # (H, n, 3)
        hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)[:, us]
        red = ((hsv[..., 0] < 10) | (hsv[..., 0] > 170)) & (hsv[..., 1] > 80)
        wts = np.array([0.5, 1.0, 1.0], np.float32)                                     # light varies most
        ref = np.median(lab[int(self.ref_rows[0] * H):int(self.ref_rows[1] * H)].reshape(-1, 3), axis=0)
        start = np.linalg.norm((lab[H - 4:].mean(0) - ref) * wts, axis=-1) < 2 * self.tol   # starts on floor
        run_mean = lab[H - 1].copy()
        miss = np.zeros(len(us), int)
        end = np.full(len(us), -1)
        alive = start.copy()
        for v in range(H - 1, -1, -1):
            if not alive.any():
                break
            d = np.linalg.norm((lab[v] - run_mean) * wts, axis=-1)
            floor = (d < self.tol) | red[v]
            run_mean = np.where((alive & floor & ~red[v])[:, None], 0.85 * run_mean + 0.15 * lab[v], run_mean)
            miss = np.where(floor, 0, miss + 1)
            stop = alive & (miss >= self.min_run)
            end[stop] = v + self.min_run
            alive &= ~stop
        end[alive] = 0                                                                  # floor to the top
        end[~start] = -1
        return us, end

    def update(self, grid, frame):
        """Add the camera's evidence to `grid` (navigation.occupancy.OccupancyGrid). Returns the number of columns
        used. Keeps two count layers on the grid: cam_free (seen as open floor) and cam_end (where the floor ended);
        grid.cam_veto = cam_free >= veto_n and cam_end == 0 overrides LiDAR occupancy in the planning map."""
        from scipy.ndimage import median_filter
        rgb, K, T = frame.rgb, frame.K, frame.T_world_cam
        us, vs = self.floor_ends(rgb)
        R, cam = T[:3, :3], T[:3, 3]
        d = np.stack([(us + 0.5 - K[0, 2]) / K[0, 0], (vs + 0.5 - K[1, 2]) / K[1, 1], np.ones(len(us))], -1) @ R.T
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(d[:, 2] < -1e-3, -cam[2] / d[:, 2], np.inf)
        dist = np.hypot(d[:, 0], d[:, 1]) * t                           # horizontal distance to the floor's end
        # a column that ran up a floor-coloured vertical surface ends near or above the horizon (far / inf): not
        # used. Thin spikes (a pole, a gap between two chair legs) are cut to their neighbours' distance.
        ok = (vs > 0) & np.isfinite(dist) & (dist < self.max_range + 2.0)
        dist = np.where(ok, dist, 0.0)
        dist = np.minimum(dist, median_filter(dist, size=5, mode="nearest"))
        ok &= dist > 0.3
        az = np.arctan2(d[:, 1], d[:, 0])
        if not hasattr(grid, "cam_free") or grid.cam_free is None or grid.cam_free.shape != grid.shape:
            grid.cam_free = np.zeros(grid.shape, np.int16)
            grid.cam_end = np.zeros(grid.shape, np.int16)
        occ = grid.occupied()
        step = grid.res * 0.5
        free_cells, end_cells = [], []
        n = 0
        for a, dh, good in zip(az, dist, ok):
            if not good:
                continue
            n += 1
            u = np.array([np.cos(a), np.sin(a)])
            reach = min(dh - self.margin, self.max_range)
            if reach > step:
                free_cells.append(cam[:2] + np.outer(np.arange(step, reach, step), u))
            if dh <= self.max_range:                                    # the floor ends here
                end_cells.append(cam[:2] + np.outer(np.arange(dh - self.margin, dh + self.confirm_m, step), u))
        if free_cells:
            r, c = grid.to_cell(np.concatenate(free_cells))
            k = grid.inside(r, c)
            rc = np.unique(np.stack([r[k], c[k]], 1), axis=0)
            if len(rc):
                r, c = rc.T
                self.cleared += int(occ[r, c].sum())
                grid.logodds[r, c] = np.maximum(grid.logodds[r, c] + self.free_delta, -2.0)
                grid.seen[r, c] = True
                grid.cam_free[r, c] += 1
        if end_cells:
            r, c = grid.to_cell(np.concatenate(end_cells))
            k = grid.inside(r, c)
            rc = np.unique(np.stack([r[k], c[k]], 1), axis=0)
            if len(rc):
                r, c = rc.T
                grid.cam_end[r, c] += 1
                hit = occ[r, c]                                         # the camera confirms a LiDAR wall
                self.confirmed += int(hit.sum())
                grid.logodds[r[hit], c[hit]] = np.minimum(grid.logodds[r[hit], c[hit]] + self.occ_delta, 3.5)
        grid.cam_veto = (grid.cam_free >= self.veto_n) & (grid.cam_end == 0)
        self.frames += 1
        return n

    def stats(self, grid=None):
        out = {"frames": self.frames, "cells_cleared": self.cleared, "wall_cells_confirmed": self.confirmed}
        if grid is not None and getattr(grid, "cam_veto", None) is not None:
            out["lidar_cells_overruled"] = int((grid.cam_veto & ((grid.logodds > 0.6) | grid.low_obstacles())).sum())
        return out
