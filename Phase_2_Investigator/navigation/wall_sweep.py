"""Wall sweep: walk along the inside of everything mapped, facing the walls, to find gaps and wall pieces.

    decisions = explore_with_walls(nav, tracker, policy, cfg, max_time)   # mission + sweeps until nothing is new

Frontier exploration stops when no reachable frontier is left. On the real dog (2026-12-05) it stopped with a
1.3 m gap to the rest of the room unseen: from the middle of the room, the LiDAR's sparse returns at range
smear walls (each return fills +-2 deg), so a gap seen far off can look closed. Walking along the walls, ~0.6 m
from them, puts every stretch of wall within ~1-2 m of the LiDAR, where a gap shows clearly, and points the camera
at every wall from close up (wall pieces).

Waypoints: cells the dog can reach that are wall_band (0.45-0.8 m) from the nearest obstacle, spaced ~spacing m
apart along each contour, visited nearest first. At each one the dog turns to face the nearest obstacle and holds
for a moment (camera frames). After each waypoint, if a reachable frontier has appeared (a gap opened), the sweep
returns and the mission loop explores it. Then the sweep resumes, skipping the waypoints already visited.
"""
from __future__ import annotations

import logging

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

log = logging.getLogger("wall_sweep")


def wall_waypoints(grid, field, band=(0.45, 0.8), spacing=1.5):
    """[(xy, look_xy)]: spots along the walls and the nearest obstacle point to face from each."""
    occ = grid.occupied()
    if not occ.any():
        return []
    dist, idx = distance_transform_edt(~occ, return_indices=True)
    dist = dist * grid.res
    reach = np.isfinite(field.cum) & grid.free()
    region = (reach & (dist >= band[0])).astype(np.uint8)
    contours, _ = cv2.findContours(region, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    step = max(1, int(round(spacing / grid.res)))
    out = []
    for cnt in contours:
        cnt = cnt[:, 0, :]                                  # (col, row)
        if len(cnt) < step:
            continue
        for c, r in cnt[::step]:
            if not (reach[r, c] and dist[r, c] <= band[1]):
                continue
            orow, ocol = idx[0, r, c], idx[1, r, c]
            out.append((grid.to_xy(r, c), grid.to_xy(orow, ocol)))
    return out


def reachable_frontier(nav, tried=(), min_clear=0.45):
    """xy of a reachable frontier goal not tried before (within 0.6 m), or None."""
    from navigation.frontier import choose_frontier
    fld = nav.field(nav.tight_radius)
    got = choose_frontier(nav.grid, fld, blacklist=list(tried), black_radius=0.6, min_clear=min_clear)
    return None if got is None else np.asarray(got[1], float)


def wall_sweep(nav, max_time, visited, tried, spacing=1.5, hold_s=0.6, near=1.0):
    """Visit wall waypoints until none is left ('done'), a new reachable frontier appears ('frontier') or time is
    up ('time'). visited: xy already swept; tried: frontier goals already handed to the mission (both updated)."""
    t0 = nav.sim.time
    while nav.sim.time - t0 < max_time:
        nav._dist = nav.grid.obstacle_distance()
        fld = nav.field(nav.tight_radius)
        band = (max(0.45, nav.turn_room), 0.8)           # room to turn and face the wall there
        wps = [(p, q) for p, q in wall_waypoints(nav.grid, fld, band=band, spacing=spacing)
               if all(np.linalg.norm(p - v) > near for v in visited)]
        if not wps:
            return "done"
        at = nav.sim.state().position[:2]
        p, q = min(wps, key=lambda w: float(fld.cum[nav.grid.to_cell(w[0])]))   # nearest by path
        visited.append(np.asarray(p, float))
        d = float(np.linalg.norm(p - at))
        log.info("wall sweep: to (%.2f, %.2f), facing (%.2f, %.2f); %d waypoints left", *p, *q, len(wps) - 1)
        nav.go_to(p, timeout=20.0 + 8.0 * d, tol=0.3, final_tol=0.25, stuck_s=5.0)
        nav.turn_to(q, timeout=6.0)
        t_h = nav.sim.time
        while nav.sim.time - t_h < hold_s:
            nav.tick(0.0, 0.0, 0.0)
        fr = reachable_frontier(nav, tried)
        if fr is not None:
            tried.append(fr)
            log.info("wall sweep: a reachable frontier appeared at (%.2f, %.2f): exploring it", *fr)
            return "frontier"
    return "time"


def explore_with_walls(nav, tracker, policy, cfg, max_time, sweep=True, rounds=20):
    """The mission loop, then wall sweeps; any gap a sweep opens is explored by the mission loop until no reachable
    frontier is left (it may not stop before: the gap is what the sweep was for). Decision log."""
    from dataclasses import replace

    from navigation.mission_policy import run_mission
    t0 = nav.sim.time
    decisions = run_mission(nav, tracker, policy, max_time=max_time, cfg=cfg)
    if not sweep:
        return decisions
    cfg_gap = replace(cfg, stop_with_frontiers=False)
    visited, tried = [], []
    for _ in range(rounds):
        left = max_time - (nav.sim.time - t0)
        if left <= 5:
            break
        res = wall_sweep(nav, left, visited, tried)
        decisions.append({"t": round(nav.sim.time - t0, 1), "kind": f"wall_sweep:{res}",
                          "n_options": len(visited), "goal": None, "dist": 0.0})
        if res != "frontier":
            break
        left = max_time - (nav.sim.time - t0)
        if left <= 5:
            break
        decisions += run_mission(nav, tracker, policy, max_time=left, cfg=cfg_gap, spin=False)
    return decisions
