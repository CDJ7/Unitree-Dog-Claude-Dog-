"""One decision loop for the whole mission (replaces explore -> patrol -> verify).

At every decision the dog picks ONE option:
  frontier  - go to the edge of the unknown (LiDAR mapping),
  view      - a viewpoint that shows the camera floor / walls it has not seen (looking for tape),
  check     - a spot ~1 m from a promising stain track, facing it (confirms it up close),
  stop      - the room is mapped and nothing promising is left.
Each option is described by the same features on the dog and in the training environment
(navigation/rl/mission_env.py), so a policy distilled in the environment runs unchanged on the dog:
  HeuristicPolicy - hand-written value / travel-time utility (the rollout policy of the teacher, and a baseline);
  LearnedPolicy   - small MLP scoring each option, distilled from a privileged teacher (navigation/rl/distill_mission.py).

Ideas taken from: Co-NavGPT2 (a global planner picks among frontier options described by what has been seen, here a
small network instead of a VLM), TARE / CMU Go2_planner_suite (value per unit travel time over frontiers and
viewpoints, not nearest-frontier-first), go2-semantic-nav (object-level tracks, reachable stand-off goals).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from navigation.frontier import frontier_clusters

KINDS = ("frontier", "view", "check", "stop")
N_OPT_FEATS = 12
N_GLOBAL_FEATS = 8


@dataclass
class OptionConfig:
    max_frontiers: int = 6
    max_views: int = 4
    max_checks: int = 4
    min_clear: float = 0.45           # goals need this much room (to turn there)
    view_spacing: float = 0.5
    view_samples: int = 60
    view_min_gain: int = 25           # unseen cells a viewpoint must show
    view_range: float = 2.5
    check_dist: tuple = (0.8, 1.3)    # stand this far from a track to check it
    check_far: float = 1.8            # ... or up to this far when no spot that close has room to turn (a piece in a
                                      # narrow pocket between furniture: sim apartment study, 2026-12-03)
    check_min_sim: float = 0.40
    frontier_min_cells: int = 6
    # stop rule (2026-12-03, buildings): LiDAR maps a room from its doorway, so the map looks finished long before
    # the camera has looked around; the distilled policy then stopped with ~30 % of the floor / walls in view and
    # missed every piece in the rooms it never looked into. Stop is only offered once the camera has seen this
    # much floor and surface (walls, furniture faces), or when no frontier / viewpoint is left. 0 = off.
    min_camera_floor: float = 0.0
    min_camera_surfaces: float = 0.0
    # (2026-12-03, buildings) camera coverage only counts the map built so far, so a room never entered does not
    # count against it: the policy (distilled on single rooms) stopped with 6 frontiers left and never entered the
    # office's store room or meeting room. False: stop is not offered while a reachable frontier is left.
    stop_with_frontiers: bool = True


@dataclass
class Option:
    kind: str
    goal: np.ndarray | None = None
    look: np.ndarray | None = None
    dist: float = 0.0                 # path length (m)
    gain: float = 0.0                 # frontier cells / unseen cells in view
    track: object = None
    feats: np.ndarray = field(default_factory=lambda: np.zeros(N_OPT_FEATS, np.float32))


def _goal_near(grid, field, clear, cells, min_clear, max_cells_away=12):
    """Reachable cell with room to turn, within max_cells_away of `cells`, nearest the robot. (rc, dist m) or None."""
    r0, c0 = cells.min(axis=0) - max_cells_away
    r1, c1 = cells.max(axis=0) + max_cells_away
    rr, cc = np.mgrid[max(r0, 0):min(r1 + 1, grid.shape[0]), max(c0, 0):min(c1 + 1, grid.shape[1])]
    ok = np.isfinite(field.cum[rr, cc]) & (clear[rr, cc] >= min_clear)
    cand = np.stack([rr[ok], cc[ok]], 1)
    if not len(cand):
        return None
    dmin = np.min(np.linalg.norm(cand[:, None, :] - cells[None, ::4, :], axis=2), axis=1)
    cand = cand[dmin <= max_cells_away]
    if not len(cand):
        return None
    d = field.cum[cand[:, 0], cand[:, 1]] * grid.res
    i = int(np.argmin(d - 0.3 * (dmin[dmin <= max_cells_away] * grid.res)))   # nearer the frontier is better
    return cand[i], float(d[i])


def make_options(grid, field, cov, tracker, robot_xy, robot_yaw, cfg: OptionConfig | None = None, rng=None,
                 blacklist=(), failed=None):
    """All options at this decision (stop always included). blacklist: goals already visited or unreachable (no
    frontier / view there again); failed: only the unreachable ones (default: all of blacklist), which also rule out
    check spots. A check spot next to a frontier just visited is fine: sim apartment, 2026-12-03, a wall piece seen
    3 times was never checked because its only check spot was 0.15 m from a visited frontier goal."""
    failed = blacklist if failed is None else failed
    cfg = cfg or OptionConfig()
    rng = rng if rng is not None else np.random.default_rng(0)
    clear = grid.obstacle_distance()
    opts = []

    def banned(xy):
        return any(np.linalg.norm(xy - np.asarray(b)) < 0.5 for b in blacklist)

    # frontiers, largest first
    clusters = sorted(frontier_clusters(grid, cfg.frontier_min_cells), key=len, reverse=True)
    for cells in clusters:
        if sum(o.kind == "frontier" for o in opts) >= cfg.max_frontiers:
            break
        got = _goal_near(grid, field, clear, cells, cfg.min_clear)
        if got is None:
            continue
        rc, d = got
        xy = grid.to_xy(*rc)
        if banned(xy):
            continue
        opts.append(Option("frontier", xy, grid.to_xy(*cells.mean(axis=0)), d, float(len(cells))))
    # camera viewpoints
    if cov is not None:
        faces, floor = cov.targets()
        unseen = (faces | floor) & ~cov.seen
        k = max(1, int(cfg.view_spacing / grid.res))
        reach = np.isfinite(field.cum) & (clear >= cfg.min_clear)
        cand = np.argwhere(reach[::k, ::k]) * k
        if len(cand) > cfg.view_samples:
            cand = cand[rng.choice(len(cand), cfg.view_samples, replace=False)]
        views = []
        for r, c in cand:
            xy = grid.to_xy(r, c)
            if banned(xy):
                continue
            cells = cov.gain(xy, unseen)
            if len(cells) < cfg.view_min_gain:
                continue
            d = float(field.cum[r, c] * grid.res)
            views.append((len(cells) / (1.0 + d / 2.0), Option("view", xy, grid.to_xy(*cells.mean(axis=0)), d,
                                                               float(len(cells)))))
        views.sort(key=lambda v: -v[0])
        opts += [o for _, o in views[:cfg.max_views]]
    # checks of promising tracks
    if tracker is not None:
        for t in [t for t in tracker.promising(min_sim=cfg.check_min_sim)
                  if getattr(t, "checks", 0) < 1][:cfg.max_checks]:
            got = check_spot(grid, field, clear, t.xy, cfg)
            if got is None or any(np.linalg.norm(got[0] - np.asarray(b)) < 0.5 for b in failed):
                continue
            opts.append(Option("check", got[0], t.xy.copy(), got[1], 0.0, t))
    opts.append(Option("stop"))
    return opts


def check_spot(grid, field, clear, target_xy, cfg):
    """Reachable spot check_dist away from target_xy with room to turn (else up to check_far). (xy, path m) or None."""
    got = _check_spot(grid, field, clear, target_xy, cfg.check_dist, cfg.min_clear)
    if got is None and cfg.check_far > cfg.check_dist[1]:
        got = _check_spot(grid, field, clear, target_xy, (cfg.check_dist[0], cfg.check_far), cfg.min_clear)
    return got


def _check_spot(grid, field, clear, target_xy, dist, min_clear):
    r, c = grid.to_cell(target_xy)
    k = int(dist[1] / grid.res) + 1
    rr, cc = np.mgrid[max(r - k, 0):min(r + k + 1, grid.shape[0]), max(c - k, 0):min(c + k + 1, grid.shape[1])]
    d_t = np.hypot(rr - r, cc - c) * grid.res
    ok = (d_t >= dist[0]) & (d_t <= dist[1]) & np.isfinite(field.cum[rr, cc]) & (clear[rr, cc] >= min_clear)
    if not ok.any():
        return None
    # the track must be in sight from there (sim apartment study: from the nearest spot a shelf corner hid the piece)
    cand = np.stack([rr[ok], cc[ok]], 1)
    sight = line_of_sight(grid, grid.to_xy(cand[:, 0], cand[:, 1]), target_xy)
    if sight.any():
        keep = np.zeros_like(ok)
        keep[ok] = sight
        ok = keep
    cost = field.cum[rr[ok], cc[ok]] * grid.res + 0.5 * np.abs(d_t[ok] - 1.0)
    i = int(np.argmin(cost))
    return grid.to_xy(rr[ok][i], cc[ok][i]), float(field.cum[rr[ok][i], cc[ok][i]] * grid.res)


def line_of_sight(grid, from_xy, target_xy, skip_end=0.15):
    """(N,) bool: no occupied map cell between each from_xy and target_xy (the last skip_end m, where the target
    itself may sit on a wall, is not checked)."""
    p = np.asarray(from_xy, float).reshape(-1, 2)
    q = np.asarray(target_xy, float)[:2]
    d = np.linalg.norm(q - p, axis=1)
    n = max(2, int(d.max() / (grid.res * 0.5)) + 1)
    f = np.linspace(0.0, 1.0, n)
    pts = p[:, None, :] + (q - p)[:, None, :] * f[None, :, None]
    r, c = grid.to_cell(pts)
    inside = grid.inside(r, c)
    occ = grid.occupied()[np.where(inside, r, 0), np.where(inside, c, 0)] & inside
    occ &= (1.0 - f[None, :]) * d[:, None] > skip_end
    return ~occ.any(1)


def global_state(grid, cov, tracker, t_elapsed, n_frontier_cells):
    cv = cov.coverage() if cov is not None else {"floor": 0.0, "surfaces": 0.0}
    prom = tracker.promising() if tracker is not None else []
    conf = tracker.confirmed() if tracker is not None else []
    return np.array([
        min(t_elapsed / 300.0, 2.0),
        cv["floor"], cv["surfaces"],
        min(n_frontier_cells / 200.0, 2.0),
        min(len(prom) / 5.0, 2.0),
        min(len(conf) / 5.0, 2.0),
        min(float(grid.free().sum()) * grid.res ** 2 / 40.0, 2.0),
        max((t.priority() for t in prom), default=0.0),
    ], np.float32)


def featurize(opts, robot_xy, robot_yaw):
    for o in opts:
        f = np.zeros(N_OPT_FEATS, np.float32)
        f[KINDS.index(o.kind)] = 1.0
        if o.kind != "stop":
            f[4] = min(o.dist / 5.0, 2.0)
            f[5] = math.log1p(o.gain) / 6.0
            to = o.goal - np.asarray(robot_xy)
            f[6] = abs((math.atan2(to[1], to[0]) - robot_yaw + math.pi) % (2 * math.pi) - math.pi) / math.pi
            if o.track is not None:
                t = o.track
                f[7] = 1.0 if t.similarity is None else t.similarity
                f[8] = t.priority()
                f[9] = min(t.frames / 20.0, 2.0)
                f[10] = min(t.nearest / 3.0, 2.0)
                f[11] = min(t.sigma / 0.3, 2.0)
        o.feats = f
    return opts


# ------------------------------------------------------------------ policies
class HeuristicPolicy:
    """Value per unit travel: frontiers by size, views by unseen cells, checks by track priority; stop when nothing
    is worth doing. The rollout policy of the teacher and the baseline the student must beat."""

    def __init__(self, w_frontier=1.0, w_view=0.6, w_check=2.5, travel_m=1.5, min_value=0.15):
        self.w_frontier, self.w_view, self.w_check = w_frontier, w_view, w_check
        self.travel_m, self.min_value = travel_m, min_value

    def scores(self, opts, g):
        out = []
        for o in opts:
            if o.kind == "stop":
                out.append(self.min_value)
                continue
            if o.kind == "frontier":
                v = self.w_frontier * (1.0 + min(o.gain, 200) / 40.0)
            elif o.kind == "view":
                v = self.w_view * min(o.gain, 600) / 150.0
            else:
                v = self.w_check * (o.track.priority() if o.track is not None else 0.5)
            out.append(v / (1.0 + o.dist / self.travel_m))
        return np.array(out, np.float32)

    def choose(self, opts, g, rng=None):
        return int(np.argmax(self.scores(opts, g)))


class LearnedPolicy:
    """MLP(option feats ++ global feats) -> score; the highest-scoring option is taken."""

    def __init__(self, path, device="cpu"):
        import torch
        ck = torch.load(path, map_location=device, weights_only=False)
        self.net = make_net(ck.get("hidden", 64), ck.get("depth", 2))
        self.net.load_state_dict(ck["state_dict"])
        self.net.eval()
        self.torch = torch

    def scores(self, opts, g):
        x = stack_inputs(opts, g)
        with self.torch.no_grad():
            return self.net(self.torch.as_tensor(x)).squeeze(-1).numpy()

    def choose(self, opts, g, rng=None):
        return int(np.argmax(self.scores(opts, g)))


def stack_inputs(opts, g):
    return np.stack([np.concatenate([o.feats, g]) for o in opts]).astype(np.float32)


def make_net(hidden=64, depth=2):
    import torch.nn as nn
    layers, n = [], N_OPT_FEATS + N_GLOBAL_FEATS
    for _ in range(depth):
        layers += [nn.Linear(n, hidden), nn.ReLU()]
        n = hidden
    return nn.Sequential(*layers, nn.Linear(n, 1))


def load_policy(spec, device="cpu"):
    """'heuristic' or a path to a distilled policy (.pt)."""
    if spec in (None, "", "heuristic"):
        return HeuristicPolicy()
    if str(spec).endswith(".json"):                  # tuned heuristic weights (CEM on mission score)
        import json
        return HeuristicPolicy(**json.load(open(spec)))
    return LearnedPolicy(spec, device)


# ------------------------------------------------------------- on the dog
def run_mission(nav, tracker, policy, max_time=420.0, cfg: OptionConfig | None = None, spin=True,
                on_decision=None):
    """The whole mission on a Navigator (the real dog or the simulator): decide, execute, repeat, until the
    policy stops or time runs out. tracker is fed by the evidence hook. Returns the decision log."""
    from navigation.velocity import NAV_LIMITS
    cfg = cfg or OptionConfig()
    t0 = nav.sim.time
    rng = np.random.default_rng(0)
    if spin:                                         # one look around before the first decision
        wz = getattr(nav, "limits", NAV_LIMITS).wz
        for _ in range(int(2 * math.pi / wz / 0.1)):
            nav.tick(0, 0, wz)
    if hasattr(nav.sim, "map_grid"):                 # the real session: wall depth from the map (low wall pieces)
        nav.sim.map_grid = nav.grid
    decisions, blacklist, failed = [], [], []
    while nav.sim.time - t0 < max_time:
        st = nav.sim.state()
        nav._dist = nav.grid.obstacle_distance()
        fld = nav.field(nav.tight_radius)
        tracker.merge()
        opts = make_options(nav.grid, fld, nav.coverage, tracker, st.position[:2], st.yaw, cfg, rng, blacklist, failed)
        featurize(opts, st.position[:2], st.yaw)
        from navigation.frontier import frontier_cells
        g = global_state(nav.grid, nav.coverage, tracker, nav.sim.time - t0, int(frontier_cells(nav.grid).sum()))
        cov = nav.coverage.coverage()
        if (cov["floor"] < cfg.min_camera_floor or cov["surfaces"] < cfg.min_camera_surfaces) and \
                any(x.kind in ("frontier", "view") for x in opts):
            opts = [x for x in opts if x.kind != "stop"]          # not done looking yet
        if not cfg.stop_with_frontiers and any(x.kind == "frontier" for x in opts):
            opts = [x for x in opts if x.kind != "stop"]          # unexplored space left (maybe a whole room)
        k = policy.choose(opts, g)
        o = opts[k]
        rec = {"t": round(nav.sim.time - t0, 1), "kind": o.kind, "n_options": len(opts),
               "goal": None if o.goal is None else np.round(o.goal, 2).tolist(), "dist": round(o.dist, 2)}
        decisions.append(rec)
        nav.say(f"decision {len(decisions)}: {o.kind}" + ("" if o.goal is None else
                f" -> {np.round(o.goal, 2).tolist()} ({o.dist:.1f} m)") +
                (f" track sim {o.track.similarity} {o.track.frames} photos" if o.track is not None else "") +
                f"  [{', '.join(f'{x.kind[0]}' for x in opts)}]")
        if on_decision:
            on_decision(rec, opts, g, k)
        if o.kind == "stop":
            break
        ok = nav.go_to(o.goal, timeout=20.0 + 8.0 * o.dist, tol=0.3, final_tol=0.25, stuck_s=5.0)
        if ok and o.look is not None and o.kind in ("view", "check"):
            nav.turn_to(o.look, timeout=6.0)
            if o.kind == "check":
                nav.hold(0.6)                       # a few sharp frames of it
        if not ok or o.kind in ("frontier", "view"):
            blacklist.append(o.goal)                # visited or unreachable: not offered again
        if not ok:
            failed.append(o.goal)
        if o.kind == "check" and o.track is not None:
            o.track.checks = getattr(o.track, "checks", 0) + 1
        rec["reached"] = bool(ok)
    nav.tick(0, 0, 0)
    return decisions


class PhasedPolicy:
    """The old mission as a policy (for comparison only): nearest frontier until none is left, then the best
    camera viewpoint until none is left, then check every promising track, then stop."""

    def choose(self, opts, g, rng=None):
        for kind, key in (("frontier", lambda o: o.dist), ("view", lambda o: -o.gain / (1 + o.dist)),
                          ("check", lambda o: o.dist)):
            ks = [i for i, o in enumerate(opts) if o.kind == kind]
            if ks:
                return min(ks, key=lambda i: key(opts[i]))
        return len(opts) - 1

    def scores(self, opts, g):
        s = np.zeros(len(opts), np.float32)
        s[self.choose(opts, g)] = 1.0
        return s


class ExploreFirstPolicy:
    """Map the whole room first, then look: while any frontier is offered, only frontiers are considered (in the
    inner policy's own order); after that the inner policy chooses as usual (views, checks, stop). The photo tour
    after the mission goes back to every piece (navigation/photo_tour.py), so checks during exploration are
    detours (real dog 2026-12-05, user: "explore the whole room, try to be as quick as possible")."""

    def __init__(self, inner):
        self.inner = inner

    def scores(self, opts, g):
        s = np.asarray(self.inner.scores(opts, g), np.float32)
        fr = np.array([o.kind == "frontier" for o in opts])
        if fr.any():
            s = np.where(fr, s, -np.inf).astype(np.float32)
        return s

    def choose(self, opts, g, rng=None):
        return int(np.argmax(self.scores(opts, g)))
