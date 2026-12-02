"""Windows vs walls: the camera says "window", the LiDAR map says where.

The LiDAR cannot tell glass from a wall: below a window it hits the solid wall / sill (an ordinary wall in
the map), and through floor-length glass (a glass door, a full-height window) it sees the outside, so the map
gets free space beyond the glass and the planner could try to drive through it. The camera can tell: YOLO-World
detects "window" / "glass door" (perception/poi_detector.py, structure_classes).

For each detection, rays through a few of its image columns are cast on the occupancy grid from the camera:

  * if the box's bottom edge is on the floor (below the horizon, not cut off by the image edge), the glass
    meets the floor at the floor-plane distance of that edge. If the LiDAR's first obstacle along the ray is
    much further than that, the LiDAR saw through glass: vote "glass" there;
  * otherwise the first occupied cell along the ray is the wall under / around the window: vote "window".

A cell becomes a window once detections from `min_votes` different viewpoints (0.5 m / 30 deg apart) voted for it
or a neighbouring cell, each with confidence >= min_conf. A dog standing still sees the same false positive (a
picture, a TV, a doorway) in every frame; from several viewpoints it rarely repeats. Glass cells are written into the grid's low-obstacle layer, which LiDAR rays cannot
erase, so frontiers and paths stop at the glass.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation, label


class WindowMap:
    def __init__(self, grid, min_votes=3, max_range=5.0, n_cols=7, glass_margin=0.30, min_conf=0.40,
                 viewpoint_bin_m=0.5):
        self.grid = grid
        self.min_votes = min_votes
        self.max_range = max_range
        self.n_cols = n_cols
        self.glass_margin = glass_margin
        self.min_conf = min_conf
        self.viewpoint_bin_m = viewpoint_bin_m
        self._voters = {}                                    # (kind, r, c) -> set of viewpoint keys
        self.votes = np.zeros(grid.shape, np.int32)          # detections near: window above a wall / sill
        self.glass_votes = np.zeros(grid.shape, np.int32)    # ... floor-length glass the LiDAR sees through
        self.hit = np.zeros(grid.shape, bool)                # cells a window ray actually ended in
        self.glass_hit = np.zeros(grid.shape, bool)
        self.n_dets = 0

    # ------------------------------------------------------------------ input
    def observe(self, frame, dets):
        """frame: CameraFrame (K, T_world_cam, rgb); dets: window / glass-door ObjectDets of that frame."""
        if not dets:
            return
        g = self.grid
        occ = g.occupied()
        K, T = frame.K, frame.T_world_cam
        H, W = frame.rgb.shape[:2]
        o = T[:3, 3]
        z = T[:3, 2]
        vp = (int(np.floor(o[0] / self.viewpoint_bin_m)), int(np.floor(o[1] / self.viewpoint_bin_m)),
              int(np.floor((np.degrees(np.arctan2(z[1], z[0])) % 360) / 30)))
        for d in dets:
            if getattr(d, "conf", 1.0) < self.min_conf:
                continue
            self.n_dets += 1
            x1, y1, x2, y2 = d.bbox
            w = x2 - x1
            bottom_on_floor = y2 < H - 3                     # cut off by the image edge: the base is not visible
            win, glass = [], []
            for u in np.linspace(x1 + 0.15 * w, x2 - 0.15 * w, self.n_cols):
                ray = T[:3, :3] @ np.array([(u - K[0, 2]) / K[0, 0], ((y1 + y2) / 2 - K[1, 2]) / K[1, 1], 1.0])
                dxy = ray[:2] / max(np.linalg.norm(ray[:2]), 1e-9)
                r_occ = self._first_occupied(o[:2], dxy, occ)
                r_floor = None
                if bottom_on_floor:
                    rb = T[:3, :3] @ np.array([(u - K[0, 2]) / K[0, 0], (y2 - K[1, 2]) / K[1, 1], 1.0])
                    if rb[2] < -1e-3:
                        t = -o[2] / rb[2]
                        r_floor = float(np.linalg.norm(rb[:2] * t))
                        if r_floor > self.max_range:
                            r_floor = None
                if r_floor is not None and (r_occ is None or r_occ > r_floor + self.glass_margin):
                    glass.append(o[:2] + dxy * r_floor)
                elif r_occ is not None:
                    win.append(o[:2] + dxy * r_occ)
            self._vote("w", self.votes, self.hit, win, vp)
            self._vote("g", self.glass_votes, self.glass_hit, glass, vp)
        self.apply()

    def _first_occupied(self, xy0, dxy, occ):
        g = self.grid
        t = np.arange(1, int(self.max_range / (g.res * 0.5))) * g.res * 0.5
        r, c = g.to_cell(xy0[None] + dxy[None] * t[:, None])
        ok = g.inside(r, c)
        hit = np.zeros(len(t), bool)
        hit[ok] = occ[r[ok], c[ok]]
        if not hit.any():
            return None
        return float(t[hit.argmax()])

    def _vote(self, kind, votes, hit, xys, vp):
        """One vote per viewpoint for every cell the detection's rays ended in and their 8 neighbours
        (neighbouring viewpoints land in neighbouring cells). votes[r, c] = distinct viewpoints so far."""
        if not xys:
            return
        r, c = self.grid.to_cell(np.asarray(xys))
        ok = self.grid.inside(r, c)
        if not ok.any():
            return
        mask = np.zeros(self.grid.shape, bool)
        mask[r[ok], c[ok]] = True
        hit[mask] = True
        for r, c in np.argwhere(binary_dilation(mask, np.ones((3, 3), bool))):
            seen = self._voters.setdefault((kind, r, c), set())
            if vp not in seen:
                seen.add(vp)
                votes[r, c] += 1

    def apply(self):
        """Glass confirmed by enough votes becomes a permanent obstacle (a virtual wall)."""
        glass = self.glass_cells()
        if glass.any():
            self.grid.low_hits[glass] = np.maximum(self.grid.low_hits[glass], 2)
            self.grid.seen[glass] = True

    # ------------------------------------------------------------------ output
    def glass_cells(self):
        return (self.glass_votes >= self.min_votes) & self.glass_hit

    def window_cells(self):
        return ((self.votes >= self.min_votes) & self.hit) | self.glass_cells()

    def segments(self, min_len=0.25):
        """Window segments: [{"kind", "start", "end", "length_m", "votes"}] from connected window cells."""
        g = self.grid
        win = self.window_cells()
        glass = self.glass_cells()
        lab, n = label(binary_dilation(win, np.ones((3, 3), bool)), structure=np.ones((3, 3), bool))
        out = []
        for k in range(1, n + 1):
            rr, cc = np.nonzero((lab == k) & win)
            if len(rr) < 2:
                continue
            xy = g.to_xy(rr, cc)
            m = xy.mean(0)
            _, _, vt = np.linalg.svd(xy - m, full_matrices=False)
            s = (xy - m) @ vt[0]
            a, b = m + vt[0] * s.min(), m + vt[0] * s.max()
            length = float(np.linalg.norm(b - a)) + g.res
            if length < min_len:
                continue
            out.append({"kind": "glass (floor-length)" if glass[rr, cc].mean() > 0.5 else "window",
                        "start": np.round(a, 2).tolist(), "end": np.round(b, 2).tolist(),
                        "length_m": round(length, 2),
                        "votes": int(self.votes[rr, cc].sum() + self.glass_votes[rr, cc].sum())})
        return out

    def report(self):
        win = self.window_cells()
        occ = self.grid.occupied()
        return {"window_detections": self.n_dets, "window_cells": int(win.sum()),
                "wall_cells": int((occ & ~win).sum()), "segments": self.segments()}
