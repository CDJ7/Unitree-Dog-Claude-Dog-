"""Crime-path reconstruction from a point-of-interest map, with no body in the scene.

Answers, for a detective, "where was the victim most likely attacked, where did they most likely end up, and
which way did someone bleeding (or carrying a bloody weapon) move?" It uses only where stains are, how much
staining there is and which surface it is on (no pattern analysis, which a low-quality camera can't support):

1. Attack spot. Raised staining (walls/furniture above raised_min_z) is spatter from a blow or a cut. The
   group with the most staining marks the attack; the victim stood about attack_standoff_m out from that wall
   (along its normal). With no raised staining, the largest floor concentration is used instead.
2. Fallout. Floor stains at the foot of that wall (within fallout_m) are spatter that fell. They support the
   attack spot but say nothing about where the victim went.
3. Final location, two hypotheses (stains alone can't tell who was bleeding):
   H1 "collapsed near the attack": the largest floor concentration within near_m of the attack spot (or the
      attack spot itself if there is none). In the five sim scenarios the victim ended 0.2-1.1 m from it.
   H2 "moved along the trail": the far end of a chain of floor stains leading away from the attack spot.
      This is either the victim walking away bleeding or the attacker leaving with a dripping weapon.
4. Path: attack -> H1, and the trail as an ordered route. Weapon-like objects near it are listed.

Every distance is in CrimePathConfig; evaluation/run_crime_path_eval.py scores it against sim ground truth.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np

from analysis.poi_map import POIMap, dist_xy

WEAPON_LIKE = {"knife", "scissors", "baseball bat", "bat", "pipe", "hammer", "bottle", "wine glass", "golf club",
               "tennis racket", "axe", "gun", "pistol", "crowbar", "rock", "brick"}


@dataclass
class CrimePathConfig:
    # Camera stains seen fewer times than this are ignored: a red object in shadow can pass the colour test
    # once or twice, real staining is confirmed from many views (sim scene 5: the red cushion was seen 2x and
    # outweighed the real spatter, seen 9-28x; with 3 the attack error went from 3.2 m to 0.35 m).
    min_obs: int = 3
    raised_min_z: float = 0.30        # stains higher than this on walls/furniture count as spatter
    spatter_link_m: float = 1.0       # spatter POIs closer than this are one group
    attack_standoff_m: float = 0.50   # victim's distance out from the spattered wall at the moment of the attack
    fallout_m: float = 0.60           # floor stains this close to the spatter group's base are fallen spatter
    floor_link_m: float = 0.50        # floor stains closer than this form one concentration
    near_m: float = 1.50              # H1: look for a floor concentration this close to the attack spot
    trail_gap_m: float = 1.60         # max gap between consecutive stains of a trail
    min_trail_m: float = 1.00         # a trail must lead at least this far from the attack spot
    weapon_near_m: float = 2.00       # weapon-like objects this close to the path are listed
    # floor-only scenes (no raised spatter)
    wall_tie_m: float = 0.20          # trail ends whose wall distances differ less than this: no preferred end
    slump_m: float = 1.20             # a wall this close to the attack-end: the victim likely slumped against it
    sit_off_wall_m: float = 0.30      # body centre this far from the wall when sitting against it


@dataclass
class Hypothesis:
    name: str
    xy: tuple
    confidence: float
    why: str


@dataclass
class Reconstruction:
    attack: Hypothesis | None
    finals: list = field(default_factory=list)       # Hypothesis, best first
    trail: list = field(default_factory=list)        # [(x, y)] from the attack spot outwards
    evidence: dict = field(default_factory=dict)     # role -> [POI ids]
    weapons: list = field(default_factory=list)      # [(POI id, label, distance to path)]

    def path(self):
        """The most likely sequence of places: attack spot, then the best final location."""
        pts = [self.attack.xy] if self.attack else []
        if self.finals:
            pts.append(self.finals[0].xy)
        return pts

    def summary(self):
        if self.attack is None:
            return ["No blood-like stains found: nothing to reconstruct."]
        a = self.attack
        out = [f"Likely attack spot: ({a.xy[0]:.2f}, {a.xy[1]:.2f}) m, confidence {a.confidence:.0%}. {a.why}"]
        for i, h in enumerate(self.finals):
            tag = "Most likely" if i == 0 else "Alternative"
            out.append(f"{tag} final location ({h.name}): ({h.xy[0]:.2f}, {h.xy[1]:.2f}) m, "
                       f"confidence {h.confidence:.0%}. {h.why}")
        if self.trail:
            out.append(f"Trail of {len(self.trail)} floor stain groups leading {self._trail_len():.1f} m away from "
                       "the attack spot (someone bleeding, or a dripping weapon, moved this way).")
        for pid, label, d in self.weapons:
            out.append(f"Possible weapon: {label} ({pid}), {d:.1f} m from the path.")
        return out

    def _trail_len(self):
        if not self.trail or self.attack is None:
            return 0.0
        return dist_xy(self.attack.xy, self.trail[-1])

    def to_dict(self):
        return {"attack": None if self.attack is None else asdict(self.attack),
                "finals": [asdict(h) for h in self.finals],
                "trail": [list(map(float, p)) for p in self.trail], "evidence": self.evidence,
                "weapons": self.weapons, "summary": self.summary()}


def _groups(pois, link):
    """Single-linkage groups of POIs (xy distance <= link)."""
    groups, left = [], list(pois)
    while left:
        g, frontier = [left.pop(0)], None
        frontier = [g[0]]
        while frontier:
            p = frontier.pop()
            near = [q for q in left if dist_xy(p.xy, q.xy) <= link]
            for q in near:
                left.remove(q)
            g += near
            frontier += near
        groups.append(g)
    return groups


def _centre(group):
    w = np.array([max(p.size, 1e-6) for p in group])
    xy = np.array([p.xy for p in group])
    return tuple((xy * w[:, None]).sum(0) / w.sum())


def _weight(group):
    return float(sum(p.size for p in group))


def _wall_dist_fn(walls_xy):
    """xy -> distance (m) to the nearest wall point, or inf without walls."""
    if walls_xy is None or len(walls_xy) == 0:
        return lambda xy: math.inf, lambda xy: None
    w = np.asarray(walls_xy, float).reshape(-1, 2)

    def dist(xy):
        return float(np.min(np.hypot(w[:, 0] - xy[0], w[:, 1] - xy[1])))

    def nearest(xy):
        return w[int(np.argmin(np.hypot(w[:, 0] - xy[0], w[:, 1] - xy[1])))]
    return dist, nearest


def _floor_only(floor, cfg, walls_xy):
    """No raised spatter: the floor stains form a drip trail (or one concentration). Drop positions alone don't
    show which way the bleeding person walked (that needs the drops' tail shapes, i.e. a good camera), so both
    ends are reported. The end nearer a wall is taken as the likely attack spot: a hurt victim tends to end up
    against a wall (an assumption; it holds in the random sim scenes). Returns a Reconstruction or None."""
    xy = np.array([p.xy for p in floor])
    w = np.array([max(p.size, 1e-6) for p in floor])
    c = (xy * w[:, None]).sum(0) / w.sum()
    if len(floor) < 2:
        return None
    u = np.linalg.svd(xy - c, full_matrices=False)[2][0]           # trail direction
    t = (xy - c) @ u
    if t.max() - t.min() < cfg.min_trail_m:
        return None                                                   # one concentration, not a trail
    order = np.argsort(t)
    ends = [tuple(map(float, xy[order[0]])), tuple(map(float, xy[order[-1]]))]
    wd, nearest = _wall_dist_fn(walls_xy)
    d = [wd(e) for e in ends]
    if math.isfinite(d[0]) and abs(d[0] - d[1]) > cfg.wall_tie_m:
        k = int(d[1] < d[0])
        why_end = (f"the trail end nearer a wall ({d[k]:.1f} m vs {d[1 - k]:.1f} m); drop positions alone don't "
                   "show the walking direction, so this rests on the assumption that the victim ended up at a wall")
        conf = 0.55
    else:
        k, conf = 0, 0.40
        why_end = "one end of the trail; which end can't be told from drop positions alone (needs drop shapes)"
    if k == 1:
        order, ends = order[::-1], ends[::-1]
    attack = Hypothesis("attack", ends[0], conf, f"No raised spatter: {why_end}.")
    finals = []
    near = nearest(ends[0])
    if near is not None and wd(ends[0]) <= cfg.slump_m:
        v = np.asarray(ends[0]) - near
        v = v / max(np.linalg.norm(v), 1e-9)
        p = tuple(map(float, near + v * cfg.sit_off_wall_m))
        finals.append(Hypothesis("slumped against the nearest wall", p, 0.5,
                                 f"The wall {wd(ends[0]):.1f} m from the attack-end of the trail."))
    else:
        finals.append(Hypothesis("collapsed near the attack", ends[0], 0.45,
                                 "No wall close to the attack-end: went down where the trail starts."))
    finals.append(Hypothesis("walked to the other end", ends[1], 0.4,
                             f"Far end of the {t.max() - t.min():.1f} m trail: where the bleeding person was headed "
                             "if the trail runs the other way."))
    trail = [tuple(map(float, xy[i])) for i in order]
    return Reconstruction(attack, finals, trail, {"trail": [floor[i].id for i in order]})


def reconstruct(pmap: POIMap, cfg: CrimePathConfig | None = None, walls_xy=None) -> Reconstruction:
    """walls_xy: optional (N, 2) wall / tall-obstacle points from the map (used when there is no raised spatter)."""
    cfg = cfg or CrimePathConfig()
    stains = [p for p in pmap.stains() if p.source == "ground_truth" or p.n_obs >= cfg.min_obs]
    if not stains:
        return Reconstruction(None)
    raised = [p for p in stains if p.surface in ("wall", "furniture") and p.xyz[2] >= cfg.raised_min_z]
    floor = [p for p in stains if p.surface == "floor" or (p.surface == "unknown" and p.xyz[2] < cfg.raised_min_z)]
    ev = {}
    if not raised:
        rec = _floor_only(floor, cfg, walls_xy)
        if rec is not None:
            _add_weapons(rec, pmap, cfg)
            return rec

    # 1. attack spot
    if raised:
        groups = sorted(_groups(raised, cfg.spatter_link_m), key=_weight, reverse=True)
        main = groups[0]
        base = _centre(main)
        normals = [p.normal[:2] * p.size for p in main if p.normal is not None]
        n = np.sum(normals, axis=0) if normals else np.zeros(2)
        if np.linalg.norm(n) > 1e-6:
            n = n / np.linalg.norm(n)
            attack_xy = (base[0] + n[0] * cfg.attack_standoff_m, base[1] + n[1] * cfg.attack_standoff_m)
            where = "in front of"
        else:                                                 # no normal (e.g. furniture): stay at the spatter
            attack_xy, where = base, "at"
        total = sum(_weight(g) for g in groups)
        conf = _weight(main) / total if total else 0.0
        fallout = [p for p in floor if dist_xy(p.xy, base) <= cfg.fallout_m]
        floor = [p for p in floor if p not in fallout]
        ev["spatter"] = [p.id for p in main]
        ev["fallout"] = [p.id for p in fallout]
        attack = Hypothesis("attack", tuple(map(float, attack_xy)), conf,
                            f"Standing {where} the heaviest raised spatter ({_weight(main):.0f} units on "
                            f"{len(main)} POI(s), {conf:.0%} of all raised staining)"
                            + (f", with {len(fallout)} fallen-spatter group(s) below it." if fallout else "."))
    else:
        groups = sorted(_groups(floor, cfg.floor_link_m), key=_weight, reverse=True)
        main = groups[0]
        floor = [p for p in floor if p not in main]
        ev["floor_main"] = [p.id for p in main]
        attack = Hypothesis("attack", tuple(map(float, _centre(main))), 0.5,
                            "No raised spatter: the largest floor concentration marks where the injury happened.")

    # 3. final location hypotheses
    concs = _groups(floor, cfg.floor_link_m)
    near = [g for g in concs if dist_xy(_centre(g), attack.xy) <= cfg.near_m]
    if near:
        g = max(near, key=_weight)
        ev["final_near"] = [p.id for p in g]
        h1 = Hypothesis("collapsed near the attack", tuple(map(float, _centre(g))), 0.6,
                        f"Largest floor staining within {cfg.near_m:.1f} m of the attack spot "
                        f"({_weight(g):.0f} units, {dist_xy(_centre(g), attack.xy):.1f} m from it).")
    else:
        h1 = Hypothesis("collapsed near the attack", attack.xy, 0.5,
                        "No floor staining near the attack spot: the victim most likely went down where attacked.")
    finals = [h1]

    trail, left, cur = [], list(floor), attack.xy
    while left:
        nxt = min(left, key=lambda p: dist_xy(p.xy, cur))
        if dist_xy(nxt.xy, cur) > cfg.trail_gap_m:
            break
        left.remove(nxt)
        trail.append(nxt)
        cur = nxt.xy
    trail_xy = [tuple(map(float, p.xy)) for p in trail]
    if trail and dist_xy(attack.xy, trail_xy[-1]) >= cfg.min_trail_m:
        ev["trail"] = [p.id for p in trail]
    else:
        trail_xy = []
    if trail_xy and dist_xy(trail_xy[-1], h1.xy) > cfg.floor_link_m:     # a genuinely different place
        h2 = Hypothesis("moved along the trail", trail_xy[-1], 0.4,
                        f"End of a {len(trail)}-group floor trail {dist_xy(attack.xy, trail_xy[-1]):.1f} m from the "
                        "attack spot: where the victim went if they walked away bleeding (if it was the attacker "
                        "with a dripping weapon, this is their exit route instead).")
        finals.append(h2)

    rec = Reconstruction(attack, finals, trail_xy, ev)
    _add_weapons(rec, pmap, cfg)
    return rec


def _add_weapons(rec, pmap, cfg):
    path = [rec.attack.xy] + [h.xy for h in rec.finals] + list(rec.trail)
    for o in pmap.objects():
        if o.label.lower() in WEAPON_LIKE:
            d = min(dist_xy(o.xy, q) for q in path)
            if d <= cfg.weapon_near_m:
                rec.weapons.append((o.id, o.label, round(d, 2)))
