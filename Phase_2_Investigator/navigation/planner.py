"""Global path planning on the occupancy costmap (minimum-cost path, 8-connected).

Uses scikit-image's MCP_Geometric (Dijkstra in C): one call gives the cost-to-go
from the robot to every cell, which serves both path planning and frontier
selection. Infinite-cost cells (inflated obstacles, unknown space) are impassable.
"""
from __future__ import annotations

import numpy as np
from skimage.graph import MCP_Geometric


class CostField:
    """Cumulative traversal cost from the robot's cell to every cell."""

    def __init__(self, grid, cost, start_xy, escape_radius=0.35, wider=(0.6, 0.9), min_reach=200):
        """escape_radius: the robot may stand inside an inflated zone (near a wall): cells within it that are
        inflated but not occupied get a high cost, so it can leave. If that still reaches fewer than min_reach
        cells (boxed in, e.g. by a person's legs next to it: real dog 2026-12-05, run 18, every path "unreachable"
        while the saved map had 0.51 m clearance), the escape disk widens (`wider`) and may also cross occupied
        cells. The robot's own 10 cm LiDAR guard still stops it before anything it would touch."""
        self.grid = grid
        r0, c0 = grid.to_cell(start_xy)
        occ = grid.occupied()
        self.start = (int(r0), int(c0))
        for i, rad in enumerate((escape_radius,) + tuple(wider)):
            c = cost.copy()
            k = int(rad / grid.res)
            rr, cc = np.mgrid[r0 - k:r0 + k + 1, c0 - k:c0 + k + 1]
            ok = grid.inside(rr, cc) & ((rr - r0) ** 2 + (cc - c0) ** 2 <= k * k)
            rr, cc = rr[ok], cc[ok]
            esc = ~np.isfinite(c[rr, cc])
            if i == 0:
                esc &= ~occ[rr, cc]
            c[rr[esc], cc[esc]] = np.where(occ[rr[esc], cc[esc]], 50.0, 20.0)
            if grid.inside(r0, c0) and not np.isfinite(c[r0, c0]):
                c[r0, c0] = 20.0
            self.cost = c
            self.mcp = MCP_Geometric(np.where(np.isfinite(c), c, -1.0), fully_connected=True)
            self.cum, _ = self.mcp.find_costs([self.start])
            if int(np.isfinite(self.cum).sum()) - len(rr) >= min_reach:
                break
        self.escape_used = rad

    def reachable(self):
        return np.isfinite(self.cum)

    def path_to(self, rc):
        """Waypoints (N, 2) in metres from the robot to cell rc, or None."""
        if not np.isfinite(self.cum[rc]):
            return None
        cells = np.array(self.mcp.traceback(rc))
        return self.grid.to_xy(cells[:, 0], cells[:, 1])

    def distance_to(self, rc):
        return float(self.cum[rc]) * self.grid.res


def simplify(path, spacing=0.15):
    """Resample a cell path to roughly even spacing (keeps the end point)."""
    if path is None or len(path) < 2:
        return path
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    s = np.arange(0, d[-1], spacing)
    out = np.column_stack([np.interp(s, d, path[:, 0]), np.interp(s, d, path[:, 1])])
    return np.vstack([out, path[-1]])


def nearest_reachable(field, xy, max_radius=1.0):
    """The reachable cell closest to xy (for goals inside obstacles' inflation)."""
    g = field.grid
    r0, c0 = g.to_cell(xy)
    k = int(max_radius / g.res)
    rr, cc = np.mgrid[r0 - k:r0 + k + 1, c0 - k:c0 + k + 1]
    ok = g.inside(rr, cc)
    rr, cc = rr[ok], cc[ok]
    reach = np.isfinite(field.cum[rr, cc])
    if not reach.any():
        return None
    rr, cc = rr[reach], cc[reach]
    i = int(np.argmin((rr - r0) ** 2 + (cc - c0) ** 2))
    return int(rr[i]), int(cc[i])
