"""Relocalisation: where is the robot on a saved map? (Correlative scan matching.)

The real Go2's odometry starts from zero every time it boots, so a map saved in an earlier session is in
a different frame. After a look-around, the robot has LiDAR points around it in its *current* odometry
frame. `align(grid, points_xy, pose_xy, pose_yaw)` finds the rigid transform (dx, dy, dyaw) that best lays
those points onto the saved map's walls:

- a likelihood field of the map: exp(-d^2 / 2 sigma^2), d = distance to the nearest occupied cell;
- for every candidate rotation (2 deg steps), the rotated points are rasterised and cross-correlated with
  the field by FFT, which scores every translation at once; the best (rotation, translation) wins;
- a fine search (0.5 deg) around the winner refines it.
`score` is the mean field value at the transformed points (1 = every point on a wall). A score below
`min_score` means the match is not trustworthy (a different room, or too few points).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.signal import fftconvolve


def likelihood_field(grid, sigma=0.10):
    occ = grid.occupied()
    d = distance_transform_edt(~occ) * grid.res if occ.any() else np.full(grid.shape, 9.0)
    return np.exp(-0.5 * (d / sigma) ** 2)


HINT_MARGIN = 0.15          # whole-map score this much better than the hinted one -> hint is wrong


def _rot(pts, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return pts @ np.array([[c, s], [-s, c]])


def _best_shift(field, pts, res, origin, window=None):
    """Best translation (world xy) for points (already rotated), by FFT cross-correlation, and its score.
    window = (shift_xy, radius): only translations within radius of shift_xy are allowed (a start hint)."""
    ij = np.floor(pts / res).astype(int)
    ij -= ij.min(axis=0)
    h, w = ij[:, 1].max() + 1, ij[:, 0].max() + 1
    kern = np.zeros((h, w), np.float32)
    np.add.at(kern, (ij[:, 1], ij[:, 0]), 1.0)
    corr = fftconvolve(field, kern[::-1, ::-1], mode="full")
    base = np.floor(pts / res).astype(int).min(axis=0)
    if window is not None:                 # shift of corr cell (r, c) = origin + (c-w+1, r-h+1)*res - base*res
        rr, cc = np.ogrid[:corr.shape[0], :corr.shape[1]]
        sx = origin[0] + (cc - w + 1 - base[0]) * res
        sy = origin[1] + (rr - h + 1 - base[1]) * res
        allowed = (sx - window[0][0]) ** 2 + (sy - window[0][1]) ** 2 <= window[1] ** 2
        if not allowed.any():
            return None, -1.0
        corr = np.where(allowed, corr, -np.inf)
    r, c = np.unravel_index(int(np.argmax(corr)), corr.shape)
    # full correlation: kernel cell (0, 0) lands on field cell (r - h + 1, c - w + 1)
    r0, c0 = r - h + 1, c - w + 1
    shift = origin + (np.array([c0, r0]) + 0.5) * res - (base + 0.5) * res
    return shift, float(corr[r, c]) / len(pts)


def align(grid, points_xy, pose_xy=(0.0, 0.0), pose_yaw=0.0, coarse_deg=2.0, max_points=1500, min_score=0.35,
          sigma=0.10, rng=None, hint=None):
    """Transform (dx, dy, dyaw) from the current odometry frame to the map frame, plus the robot's pose on
    the map and the match score. points_xy: (N, 2) obstacle points in the current odometry frame.
    hint = (x, y, yaw_rad, radius_m, max_dyaw_rad): the robot is known to start within radius of (x, y) on the
    map, heading within max_dyaw of yaw. Needed in near-symmetric rooms, where the best global match can be
    the room turned round (Room 101)."""
    rng = rng or np.random.default_rng(0)
    pts = np.asarray(points_xy, float)
    if len(pts) > max_points:
        pts = pts[rng.choice(len(pts), max_points, replace=False)]
    field = likelihood_field(grid, sigma)
    best = (-1.0, 0.0, None)
    pose = np.asarray(pose_xy, float)

    def window(yaw):
        if hint is None:
            return None
        return np.asarray(hint[:2], float) - _rot(pose[None], yaw)[0], float(hint[3])

    def heading_ok(yaw):
        return hint is None or abs((pose_yaw + yaw - hint[2] + np.pi) % (2 * np.pi) - np.pi) <= hint[4] + 1e-9

    for yaw in np.radians(np.arange(0, 360, coarse_deg)):
        if not heading_ok(yaw):
            continue
        shift, sc = _best_shift(field, _rot(pts, yaw), grid.res, grid.origin, window(yaw))
        if shift is not None and sc > best[0]:
            best = (sc, yaw, shift)
    if best[2] is None:
        return {"dx": 0.0, "dy": 0.0, "dyaw": 0.0, "x": float("nan"), "y": float("nan"), "yaw": float("nan"),
                "score": 0.0, "ok": False, "points": int(len(pts))}
    sc, yaw0, _ = best
    for yaw in yaw0 + np.radians(np.arange(-coarse_deg, coarse_deg + 1e-9, 0.5)):
        if not heading_ok(yaw):
            continue
        shift, s2 = _best_shift(field, _rot(pts, yaw), grid.res, grid.origin, window(yaw))
        if shift is not None and s2 >= best[0]:
            best = (s2, yaw, shift)
    # score = mean field value at the transformed points (bilinear-free: nearest cell)
    sc, yaw, shift = best
    q = _rot(pts, yaw) + shift
    r, c = grid.to_cell(q)
    ok = grid.inside(r, c)
    score = float(np.mean(np.where(ok, field[np.clip(r, 0, grid.shape[0] - 1), np.clip(c, 0, grid.shape[1] - 1)], 0)))
    robot = _rot(np.asarray(pose_xy, float)[None], yaw)[0] + shift
    out = {"dx": float(shift[0]), "dy": float(shift[1]), "dyaw": float((yaw + np.pi) % (2 * np.pi) - np.pi),
           "x": float(robot[0]), "y": float(robot[1]),
           "yaw": float((pose_yaw + yaw + np.pi) % (2 * np.pi) - np.pi),
           "score": round(score, 3), "ok": bool(score >= min_score), "points": int(len(pts))}
    if hint is not None:
        # A wrong hint (the dog isn't where it says) still gives a "best" pose inside the window. Compare with
        # the whole-map search: if that fits clearly better somewhere else, don't trust the hinted pose.
        g = align(grid, pts, pose_xy, pose_yaw, coarse_deg, max_points, min_score, sigma, rng)
        out["global"] = {k: g[k] for k in ("x", "y", "yaw", "score")}
        if g["score"] > out["score"] + HINT_MARGIN:
            out["ok"] = False
            out["why"] = (f"the dog doesn't seem to be at the start spot: the whole map fits better at "
                          f"({g['x']:.2f}, {g['y']:.2f}), heading {np.degrees(g['yaw']):.0f} deg "
                          f"(score {g['score']} vs {out['score']})")
    return out


def fit_score(grid, points_map_xy, field=None, sigma=0.10):
    """How well points already in the map frame lie on the map's walls (0-1; same measure as align's score).
    Used to notice odometry drift after relocalisation."""
    field = likelihood_field(grid, sigma) if field is None else field
    pts = np.asarray(points_map_xy, float)
    if len(pts) == 0:
        return 0.0
    r, c = grid.to_cell(pts)
    ok = grid.inside(r, c)
    return float(np.mean(np.where(ok, field[np.clip(r, 0, grid.shape[0] - 1), np.clip(c, 0, grid.shape[1] - 1)], 0)))
