"""Is every stain point of interest really a stain? Evidence photos, then a check after mapping.

While the dog explores, every stain sighting is logged with its photo (a crop around the detection plus the
annotated full frame), its world position and where the camera was (EvidenceLog). Every processed frame's camera
pose is logged too, so we also know how often each spot was IN VIEW, not only how often it was detected.

After mapping (verify()):
  1. Sightings are clustered by position into candidates (one per piece of red vinyl, ideally).
  2. Passive evidence, per candidate: frames it was detected in, distinct viewpoints it was detected from, and
     the hit ratio = detected frames / frames in which that spot was in view (inside the image, within range,
     not behind a wall). A real mark is detected again and again from different places; a reflection, a red
     object glimpsed once or a mis-placed detection is not. Every candidate is also ranked against the others.
  3. Active check (revisit()): the dog drives back to 1-2 of the spots it photographed the candidate from most
     clearly (different angles; known reachable, known to show it), faces it, holds still and takes several
     photos (no such spot: a standoff view computed from the camera's height, tilt and field of view). Detected in at least half of the photos where the spot is in view -> confirmed;
     in view but not detected -> rejected. Spots the dog cannot reach keep their passive verdict.

Verdicts: confirmed | probable (strong passive evidence, not revisited) | unconfirmed (weak, not revisited) |
rejected. The stains used for the crime-path reconstruction are the confirmed + probable ones.
Outputs: verification.json, evidence/<candidate>/ (all its photos), report.html (a page of thumbnails per
candidate to check by eye).
"""
from __future__ import annotations

import html
import json
import math
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from analysis.poi_map import POIMap


@dataclass
class VerifyConfig:
    cluster_radius: float = 0.25       # sightings within this of a candidate's centre belong to it (m)
    max_view_range: float = 4.0        # a spot further than this from the camera does not count as "in view"
    edge_margin: float = 0.05          # ... nor one in the outer 5 % of the image
    strong_frames: int = 6             # passive "strong": detected in >= this many frames ...
    strong_viewpoints: int = 2         # ... from >= this many viewpoints ...
    strong_ratio: float = 0.30         # ... in >= this fraction of the frames it was in view
    weak_frames: int = 3               # below this many frames: rejected without a revisit
    viewpoint_bin_m: float = 0.5       # viewpoints closer than this (and within 30 deg) are the same one
    revisit_views: int = 2
    revisit_frames: int = 6            # photos per view
    revisit_match_m: float = 0.40
    revisit_match_frac: float = 0.25   # ... or this fraction of the camera's distance to it, if larger      # a detection within this of the candidate counts as seeing it
    turn_clear: float = 0.45           # revisit spots need this much room to turn on the spot (10 cm guard)
    confirm_ratio: float = 0.5
    max_revisits: int = 25
    # What one mark looks like (None = any red region counts): see similarity(). Candidates are scored by how
    # similar their photos are to it, ranked by that, and only the similar ones are revisited, most similar first.
    mark: dict | None = None
    similar_min: float = 0.55          # revisit / call "probable" only candidates at least this similar
    reject_below: float = 0.35         # less similar than this: not a mark (rejected without a revisit)
    max_hue: float | None = None       # a candidate whose median hue is above this is orange, not a mark: rejected


@dataclass
class Sighting:
    i: int
    t: float
    phase: str
    xyz: np.ndarray
    surface: str
    area_cm2: float
    bbox: tuple
    cam_xy: np.ndarray
    cam_yaw: float
    frame: int                          # index into EvidenceLog.views
    crop: str = ""
    robot_xy: np.ndarray | None = None  # where the dog stood (revisits go back there)
    hue: float | None = None
    sat: float | None = None
    fill: float | None = None
    sim: float | None = None            # similarity to the mark, 0..1 (None: no mark model)
    clipped: bool = False               # touches the image edge: size unknown, not used to confirm


@dataclass
class Candidate:
    id: str
    xyz: np.ndarray
    sightings: list = field(default_factory=list)
    surface: str = "floor"
    normal: np.ndarray | None = None
    in_view: int = 0
    frames: int = 0
    viewpoints: int = 0
    ratio: float = 0.0
    rank: int = 0
    passive: str = ""
    revisit: dict | None = None
    verdict: str = ""
    reason: str = ""
    area: float = 0.0
    hue: float | None = None
    similarity: float | None = None

    def to_dict(self):
        return {"id": self.id, "xyz": np.round(self.xyz, 3).tolist(), "surface": self.surface,
                "verdict": self.verdict, "reason": self.reason, "passive": self.passive, "rank": self.rank,
                "frames_detected": self.frames, "frames_in_view": self.in_view, "hit_ratio": round(self.ratio, 3),
                "viewpoints": self.viewpoints, "sightings": len(self.sightings),
                "max_area_cm2": round(max((s.area_cm2 for s in self.sightings), default=0.0), 1),
                "median_area": round(self.area, 1), "median_hue": None if self.hue is None else round(self.hue, 1),
                "similarity": None if self.similarity is None else round(self.similarity, 2),
                "revisit": self.revisit,
                "photos": [s.crop for s in self.sightings if s.crop]}


class EvidenceLog:
    """Every stain sighting with its photo, and the camera pose of every processed frame."""

    def __init__(self, out_dir, frame_jpeg_every_s=1.0, mark=None):
        self.out = Path(out_dir)
        (self.out / "sightings").mkdir(parents=True, exist_ok=True)
        (self.out / "frames").mkdir(parents=True, exist_ok=True)
        self.views = []                 # (t, T_world_cam, K, W, H, phase)
        self.sightings = []
        self.phase = "explore"
        self.frame_jpeg_every_s = frame_jpeg_every_s
        self.mark = mark                # what one mark looks like: every sighting gets a similarity score
        self.tracker = None             # analysis/tracks.Tracker: object-level association (set by the mission)
        self._last_jpeg = -1e9

    def record(self, frame, stains, robot_xy=None):
        """One processed camera frame and its stain detections (with xyz); robot_xy = the dog's position."""
        import cv2
        H, W = frame.rgb.shape[:2]
        k = len(self.views)
        self.views.append((frame.t, frame.T_world_cam.copy(), frame.K.copy(), W, H, self.phase))
        stains = [b for b in stains if b.xyz is not None]
        if not stains:
            return []
        cam_xy, cam_yaw = cam_pose_2d(frame.T_world_cam)
        bgr = np.ascontiguousarray(frame.rgb[..., ::-1])
        out = []
        for b in stains:
            x, y, w, h = b.bbox
            pad = max(12, int(0.6 * max(w, h)))
            crop = bgr[max(y - pad, 0):min(y + h + pad, H), max(x - pad, 0):min(x + w + pad, W)].copy()
            cv2.rectangle(crop, (x - max(x - pad, 0), y - max(y - pad, 0)),
                          (x - max(x - pad, 0) + w, y - max(y - pad, 0) + h), (0, 255, 0), 1)
            i = len(self.sightings)
            name = f"sightings/s{i:05d}.jpg"
            cv2.imwrite(str(self.out / name), cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
            s = Sighting(i, float(frame.t), self.phase, np.asarray(b.xyz, float), b.surface, float(b.area_cm2),
                         tuple(int(v) for v in b.bbox), cam_xy, cam_yaw, k, name,
                         None if robot_xy is None else np.asarray(robot_xy, float)[:2].copy(),
                         getattr(b, "hue", None), getattr(b, "sat", None), getattr(b, "fill", None))
            if self.mark:
                s.sim = similarity(s, self.mark)
            # cut off by the image edge: its size is unknown (part of a big red mat looks like a vinyl piece; sim
            # building s6 confirmed a bath mat twice that way). The tracker only confirms a track that also has an
            # uncut vinyl-like photo (analysis/tracks.py)
            s.clipped = x <= 2 or y <= 2 or x + w >= W - 3 or y + h >= H - 3 or occluded(frame, b)
            self.sightings.append(s)
            if self.tracker is not None:
                self.tracker.add(k, s.xyz, s.cam_xy, s.sim, payload=s)
            out.append(s)
        if frame.t - self._last_jpeg >= self.frame_jpeg_every_s:          # annotated full frame, throttled
            self._last_jpeg = frame.t
            full = bgr.copy()
            for b in stains:
                x, y, w, h = b.bbox
                cv2.rectangle(full, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.imwrite(str(self.out / f"frames/f{k:05d}.jpg"), full)
        return out

    def save(self, path):
        json.dump({"n_frames": len(self.views),
                   "sightings": [{"i": s.i, "t": round(s.t, 2), "phase": s.phase, "xyz": np.round(s.xyz, 3).tolist(),
                                  "surface": s.surface, "area_cm2": round(s.area_cm2, 1), "bbox": s.bbox,
                                  "cam_xy": np.round(s.cam_xy, 2).tolist(), "cam_yaw_deg": round(math.degrees(s.cam_yaw), 1),
                                  "frame": s.frame, "crop": s.crop, "clipped": bool(s.clipped)}
                                 for s in self.sightings]},
                  open(path, "w"), indent=1)


def occluded(frame, b, margin=3, ratio=1.4, gap_m=0.5):
    """Is the blob in front of a much farther background on its left or right? A flat vinyl piece lies on a surface
    at the same depth as the pixels beside it; a blob much nearer than either side is the visible sliver of
    something poking out from behind an edge (sim warehouse: a fire extinguisher 5 m away, half hidden by a rack,
    took the rack's depth and looked vinyl-sized). Its size is unknown, like a blob cut off by the image edge."""
    if b.xyz is None:
        return False
    x, y, w, h = (int(v) for v in b.bbox)
    _, z = frame.project(np.asarray(b.xyz, float)[None])
    d = float(z[0])
    if not np.isfinite(d) or d <= 0:
        return False
    D = frame.depth_m
    H, W = D.shape
    sw = max(6, w // 2)
    rows = slice(max(y, 0), min(y + h, H))
    for c0, c1 in ((x - margin - sw, x - margin), (x + w + margin, x + w + margin + sw)):
        c0, c1 = max(c0, 0), min(c1, W)
        if c1 - c0 < 3:
            continue
        side = D[rows, c0:c1]
        ok = np.isfinite(side)                # no depth (e.g. map depth not trusted beside an edge): no evidence
        if ok.mean() < 0.5:
            continue
        m = float(np.median(side[ok]))
        if m > d * ratio and m > d + gap_m:
            return True
    return False


def cam_pose_2d(T):
    z = T[:3, 2]
    return np.asarray(T[:2, 3], float).copy(), float(math.atan2(z[1], z[0]))


# ---------------------------------------------------------------------- 1. clustering
def cluster(sightings, radius):
    """Centroid clustering: assign each sighting to the nearest centre within radius (else a new centre), then
    re-assign twice against the updated centres. Unlike single linkage it does not chain neighbouring marks of
    a drip trail into one."""
    if not sightings:
        return []
    pts = np.array([s.xyz for s in sightings])
    order = np.argsort([-s.area_cm2 for s in sightings])            # biggest (closest, clearest) views seed
    centres = []
    for i in order:
        if not centres or min(np.linalg.norm(np.array(centres) - pts[i], axis=1)) > radius:
            centres.append(pts[i].copy())
    centres = np.array(centres)
    for _ in range(3):
        d = np.linalg.norm(pts[:, None, :] - centres[None], axis=2)
        lab = d.argmin(1)
        keep = [k for k in range(len(centres)) if (lab == k).any()]
        centres = np.array([np.median(pts[lab == k], axis=0) for k in keep])
    d = np.linalg.norm(pts[:, None, :] - centres[None], axis=2)
    lab = d.argmin(1)
    groups = [[sightings[i] for i in np.nonzero(lab == k)[0]] for k in range(len(centres))]
    return [(centres[k], g) for k, g in enumerate(groups) if g]


# ---------------------------------------------------------------------- 2. passive evidence
def in_view(view, xyz, grid, cfg):
    _t, T, K, W, H, _ph = view
    Tcw = np.linalg.inv(T)
    pc = Tcw[:3, :3] @ xyz + Tcw[:3, 3]
    if pc[2] < 0.2 or pc[2] > cfg.max_view_range:
        return False
    u, v = K[0, 0] * pc[0] / pc[2] + K[0, 2], K[1, 1] * pc[1] / pc[2] + K[1, 2]
    m = cfg.edge_margin
    if not (m * W <= u <= (1 - m) * W and m * H <= v <= (1 - m) * H):
        return False
    if grid is None:
        return True
    from navigation.inspect import line_of_sight
    return line_of_sight(grid, T[:2, 3], xyz[:2], stop_short=0.25)


def similarity(s, mark):
    """How much one sighting (a Sighting or StainBlob) looks like the mark, 0..1. A mark has to match on every
    feature, so this is the worst of:
      size   - area (POIDetector's area_cm2 scale): 1 within [area x area_lo, area x area_hi] (the same piece
               measured 4-10 from different distances), falling by e per factor area_tol beyond;
      colour - median hue in [hue_lo, hue_hi] (red); falls by e per hue_soft beyond (orange is ~8-12);
      colour strength - median saturation from sat_lo (0) to sat_hi (1);
      shape  - fill of its rotated bounding rectangle, fill_lo (0) to fill_hi (1): a square piece fills it.
    A missing feature (old data) is left out."""
    m = {"area": 9.0, "area_lo": 0.5, "area_hi": 1.6, "area_tol": 2.2, "hue_lo": -8.0, "hue_hi": 6.0,
         "hue_soft": 2.0, "sat_lo": 35.0, "sat_hi": 85.0, "fill_lo": 0.45, "fill_hi": 0.80, **(mark or {})}
    area = max(getattr(s, "area_cm2", 0.0) or 0.0, 1e-3)
    lo, hi = m["area"] * m["area_lo"], m["area"] * m["area_hi"]
    off = math.log(lo / area) if area < lo else math.log(area / hi) if area > hi else 0.0
    parts = [math.exp(-off / math.log(m["area_tol"]))]
    hue = getattr(s, "hue", None)
    if hue is not None:
        over = max(hue - m["hue_hi"], m["hue_lo"] - hue, 0.0)
        parts.append(math.exp(-over / m["hue_soft"]))
    sat = getattr(s, "sat", None)
    if sat is not None:
        parts.append(float(np.clip((sat - m["sat_lo"]) / (m["sat_hi"] - m["sat_lo"]), 0.0, 1.0)))
    fill = getattr(s, "fill", None)
    if fill is not None:
        parts.append(float(np.clip((fill - m["fill_lo"]) / (m["fill_hi"] - m["fill_lo"]), 0.0, 1.0)))
    return float(min(parts))


def describe_looks(cand, g):
    cand.area = float(np.median([s.area_cm2 for s in g]))
    hues = [s.hue for s in g if s.hue is not None]
    cand.hue = float(np.median(hues)) if hues else None
    sims = [s.sim for s in g if s.sim is not None]
    cand.similarity = float(np.median(sims)) if sims else None


def priority(cand):
    """Revisit / ranking order: as vinyl-like as possible AND seen in many photos (one photo is weak evidence):
    similarity x (1 - e^(-photos / 6)). Without a mark model, photos alone."""
    return (1.0 if cand.similarity is None else cand.similarity) * (1.0 - math.exp(-cand.frames / 6.0))


def looks(cand):
    return f"size {cand.area:.0f}" + ("" if cand.hue is None else f", hue {cand.hue:.0f}")


def live_ranking(log, cfg=None, top=8):
    """The candidates so far, most vinyl-like first (cheap: no visibility check). For the live progress."""
    cfg = cfg or VerifyConfig()
    explore = [s for s in log.sightings if s.phase == "explore"]
    out = []
    for c, g in cluster(explore, cfg.cluster_radius):
        cand = Candidate("", c, g)
        describe_looks(cand, g)
        cand.frames = len({s.frame for s in g})
        out.append(cand)
    out.sort(key=lambda c: -priority(c))
    return [{"xy": np.round(c.xyz[:2], 2).tolist(), "photos": c.frames,
             "similarity": None if c.similarity is None else round(c.similarity, 2), "looks": looks(c)}
            for c in out[:top]]


def viewpoints(sightings, bin_m):
    keys = set()
    for s in sightings:
        keys.add((int(math.floor(s.cam_xy[0] / bin_m)), int(math.floor(s.cam_xy[1] / bin_m)),
                  int(math.floor((math.degrees(s.cam_yaw) % 360) / 30))))
    return len(keys)


def passive_evidence(log, grid, cfg=None):
    cfg = cfg or VerifyConfig()
    explore = [s for s in log.sightings if s.phase == "explore"]
    cands = []
    tracker = getattr(log, "tracker", None)
    if tracker is not None:                    # object-level tracks (analysis/tracks.py): close photos decide
        tracker.merge()
        groups, up_close = [], {}
        for t in tracker.tracks:
            g = [m[5] for m in t.members if isinstance(m[5], Sighting)]
            if g:
                z = float(np.mean([s.xyz[2] for s in g]))
                groups.append((np.array([t.xy[0], t.xy[1], z]), g))
                up_close[id(g[0])] = t.confirmed
    else:
        groups, up_close = cluster(explore, cfg.cluster_radius), {}
    for k, (c, g) in enumerate(groups):
        cand = Candidate(f"C{k}", c, g)
        surf = [s.surface for s in g]
        cand.surface = max(set(surf), key=surf.count)
        frames = {s.frame for s in g}
        cand.frames = len(frames)
        cand.viewpoints = viewpoints(g, cfg.viewpoint_bin_m)
        seen = {k for k, v in enumerate(log.views) if v[5] == "explore" and in_view(v, c, grid, cfg)}
        cand.in_view = len(seen | frames)          # a detection means it was in view, whatever the map says
        cand.ratio = cand.frames / max(cand.in_view, 1)
        describe_looks(cand, g)
        # unlike the vinyl over ALL its photos -> not a mark, even if a few close photos looked like it: part of a
        # big red object (a bath mat, a toolbox) can look vinyl-sized in a photo (sim buildings 2026-12-03: three
        # false confirmations at similarity 0.07-0.10; every real piece was >= 0.62)
        if cand.similarity is not None and cand.similarity < cfg.reject_below:
            cand.passive = f"not a mark: unlike the vinyl (similarity {cand.similarity:.2f}; {looks(cand)})"
        elif up_close.get(id(g[0])):
            cand.passive = "confirmed up close"
        elif cand.frames >= cfg.strong_frames and cand.viewpoints >= cfg.strong_viewpoints and \
                cand.ratio >= cfg.strong_ratio and (cand.similarity is None or cand.similarity >= cfg.similar_min):
            cand.passive = "strong"
        elif cand.frames >= cfg.weak_frames:
            cand.passive = "weak"
        else:
            cand.passive = "too few sightings"
        cands.append(cand)
    # rank against each other: most like the vinyl and seen in the most photos first (see priority())
    for r, cand in enumerate(sorted(cands, key=lambda c: (-priority(c), -c.ratio))):
        cand.rank = r + 1
    cands.sort(key=lambda c: c.rank)
    for k, cand in enumerate(cands):
        cand.id = f"C{k}"
    return cands


# ---------------------------------------------------------------------- 3. revisit
def match_radius(cfg, range_m):
    """How far a revisit detection may land from the candidate and still be it: floor positions from one camera
    get worse with range (a 0.5 deg tilt error moves a mark 2 m away by ~0.2 m) and odometry drifts between the
    passes; run 20261202_175007 saw C1 ~0.5 m off at 2.25 m."""
    return max(cfg.revisit_match_m, cfg.revisit_match_frac * float(range_m))


def revisit(nav, det, log, cand, out_dir, cfg=None):
    """Drive back to 1-2 views of the candidate, face it, take photos. Returns a dict."""
    import cv2
    cfg = cfg or VerifyConfig()
    views = past_views(nav, cand, cfg)
    if not views:
        from navigation.inspect import standoff_views
        normal = np.array([0, 0, 1.0]) if cand.surface in ("floor", "unknown", "furniture") or cand.normal is None \
            else cand.normal
        views = standoff_views(nav, cand.xyz, normal, n_views=cfg.revisit_views, radius=0.15,
                               min_dist=view_distance(nav, cand.xyz))
    res = {"planned_views": len(views), "reached_views": 0, "photos_in_view": 0, "photos_detected": 0, "photos": []}
    if not views:
        res["result"] = "no free spot to view it from"
        return res
    folder = Path(out_dir) / "evidence" / cand.id
    folder.mkdir(parents=True, exist_ok=True)
    nav.say(f"verify {cand.id} at {np.round(cand.xyz[:2], 2).tolist()} ({cand.frames} frames so far, "
            f"{len(views)} views)")
    for vk, (xy, _d, _a) in enumerate(views):
        if not nav.go_to(xy, timeout=60.0, tol=0.25, final_tol=0.15):
            nav.say(f"  view {vk}: could not reach {np.round(xy, 2).tolist()}")
            continue
        faced = face(nav, cand.xyz[:2])
        nav.hold(1.0)                                       # settle: no motion blur, pose up to date
        st = nav.sim.state()
        to = cand.xyz[:2] - st.position[:2]
        err = math.degrees((math.atan2(to[1], to[0]) - st.yaw + math.pi) % (2 * math.pi) - math.pi)
        res.setdefault("views", []).append({"goal": np.round(xy, 2).tolist(), "at": np.round(st.position[:2], 2).tolist(),
                                            "dist_m": round(float(np.linalg.norm(to)), 2),
                                            "heading_error_deg": round(err, 1), "turn_done": bool(faced)})
        res["reached_views"] += 1
        for i in range(cfg.revisit_frames):
            try:
                frame = nav.sim.camera()
            except RuntimeError:
                nav.hold(0.3)
                continue
            stains, _objs = det.detect_frame(frame)
            log.record(frame, stains, nav.sim.state().position)
            uv, z = frame.project(cand.xyz)
            Hh, Ww = frame.rgb.shape[:2]
            visible = bool(z[0] > 0.2 and 0 <= uv[0, 0] < Ww and 0 <= uv[0, 1] < Hh)
            match_r = match_radius(cfg, np.linalg.norm(cand.xyz[:2] - frame.T_world_cam[:2, 3]))
            hit = any(b.xyz is not None and np.linalg.norm(b.xyz[:2] - cand.xyz[:2]) <= match_r and
                      (not getattr(log, "mark", None) or similarity(b, log.mark) >= cfg.reject_below) for b in stains)
            res["photos_in_view"] += int(visible or hit)
            res["photos_detected"] += int(hit)
            img = np.ascontiguousarray(frame.rgb[..., ::-1]).copy()
            for b in stains:
                x, y, w, h = b.bbox
                cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0) if b.xyz is not None and
                              np.linalg.norm(b.xyz[:2] - cand.xyz[:2]) <= match_r else (0, 200, 255), 2)
            if visible:
                cv2.drawMarker(img, (int(uv[0, 0]), int(uv[0, 1])), (255, 0, 255), cv2.MARKER_CROSS, 18, 2)
            name = f"evidence/{cand.id}/revisit_v{vk}_{i}.jpg"
            cv2.imwrite(str(Path(out_dir) / name), img)
            res["photos"].append(name)
            nav.hold(0.3)
    n, k = res["photos_in_view"], res["photos_detected"]
    if res["reached_views"] == 0:
        res["result"] = "could not reach a view"
    elif n == 0:
        res["result"] = "reached, but the spot was never in the image"
    else:
        res["result"] = f"detected in {k}/{n} photos"
    nav.say(f"  {cand.id}: {res['result']}")
    return res


def face(nav, target_xy, tries=3):
    """Turn to face target_xy. When the guard blocks the turn on the spot (too close to something), make room
    with the navigator's collision-free arc (the three-point turn go_to uses) and try again."""
    for _ in range(tries):
        if nav.turn_to(target_xy):
            return True
        st = nav.sim.state()
        to = np.asarray(target_xy) - st.position[:2]
        err = (math.atan2(to[1], to[0]) - st.yaw + math.pi) % (2 * math.pi) - math.pi
        man = nav.safety.free_maneuver(st, err, nav.grid.occupied_points_near(st.position[:2], 1.2),
                                       allowed=getattr(nav.sim, "guard_allows", None))
        if man is None:
            return False
        for _ in range(8):
            nav.tick(*man)
    return nav.turn_to(target_xy)


def past_views(nav, cand, cfg):
    """Up to revisit_views spots the dog stood on when it detected the candidate, nearest to 1 m from it first
    (positions are least accurate far away: run 20261202_175007 revisited C1 from 2.25 m and missed it),
    at least 0.5 m or 30 deg apart, still free on the map. [(xy, dist, angle)] like standoff_views."""
    clear = nav.grid.obstacle_distance()
    out = []
    def closeness(s):
        return abs(float(np.linalg.norm(cand.xyz[:2] - s.robot_xy)) - 1.0) if s.robot_xy is not None else 9.0
    for s in sorted(cand.sightings, key=closeness):
        if s.robot_xy is None:
            continue
        r, c = nav.grid.to_cell(s.robot_xy)
        if not nav.grid.inside(r, c) or clear[r, c] < cfg.turn_clear:
            continue
        to = cand.xyz[:2] - s.robot_xy
        ang = math.degrees(math.atan2(to[1], to[0]))
        if any(np.linalg.norm(s.robot_xy - xy) < 0.5 and abs((ang - a + 180) % 360 - 180) < 30 for xy, _d, a in out):
            continue
        out.append((s.robot_xy.copy(), float(np.linalg.norm(to)), ang))
        if len(out) >= cfg.revisit_views:
            break
    return out


def view_distance(nav, xyz):
    """Robot-centre distance at which `xyz` appears in the lower-middle of the camera image (half way between
    the image centre and its bottom edge), from the camera's real height, tilt and field of view. The camera
    sits ahead of the body centre, so a standoff measured from the body alone puts floor marks below the frame."""
    try:
        T = nav.sim.camera_pose()
        f = nav.sim.camera()
    except RuntimeError:
        return None
    H = f.rgb.shape[0]
    half_vfov = math.atan(H / 2 / f.K[1, 1])
    pitch = math.asin(float(np.clip(T[2, 2] * -1, -1, 1)))         # optical axis below horizontal (rad)
    dep = pitch + half_vfov / 2
    dz = T[2, 3] - xyz[2]
    if dep <= math.radians(3) or dz <= 0:
        return None
    st = nav.sim.state()
    ahead = float(np.linalg.norm(T[:2, 3] - st.position[:2]))       # camera ahead of the body centre
    return dz / math.tan(dep) + ahead


def decide(cand, cfg=None):
    cfg = cfg or VerifyConfig()
    r = cand.revisit
    if cfg.max_hue is not None and cand.hue is not None and cand.hue > cfg.max_hue:
        cand.verdict = "rejected"
        cand.reason = f"orange, not red vinyl (median hue {cand.hue:.1f} > {cfg.max_hue:g})"
        return cand
    if cand.passive.startswith("not a mark"):
        cand.verdict, cand.reason = "rejected", cand.passive
        return cand
    if cand.passive == "confirmed up close":
        cand.verdict = "confirmed"
        cand.reason = (f"seen up close and vinyl-like in several photos from different viewpoints "
                       f"({cand.frames} photos, similarity {cand.similarity if cand.similarity is None else round(cand.similarity, 2)})")
        return cand
    if r and r.get("photos_in_view", 0) > 0:
        ratio = r["photos_detected"] / r["photos_in_view"]
        if ratio >= cfg.confirm_ratio:
            cand.verdict, cand.reason = "confirmed", f"seen again on the revisit ({r['result']})"
        else:
            cand.verdict, cand.reason = "rejected", f"not there on the revisit ({r['result']})"
        return cand
    why = f"{cand.frames} frames, {cand.viewpoints} viewpoints, hit ratio {cand.ratio:.2f}"
    if cand.passive == "strong":
        cand.verdict, cand.reason = "probable", f"strong evidence while exploring ({why}); not revisited"
    elif cand.passive == "weak":
        cand.verdict, cand.reason = "unconfirmed", f"weak evidence ({why}); not revisited"
    elif cand.passive.startswith("not a mark"):
        cand.verdict, cand.reason = "rejected", f"{cand.passive} ({why})"
    else:
        cand.verdict, cand.reason = "rejected", f"too few sightings ({why})"
    if r:
        cand.reason += f" - revisit: {r.get('result')}"
    return cand


def verify(nav, det, log, out_dir, cfg=None, max_time=300.0, active=True):
    """The whole check. Returns the candidates with verdicts (also written to verification.json)."""
    cfg = cfg or VerifyConfig()
    cands = passive_evidence(log, nav.grid if nav is not None else None, cfg)
    if nav is not None:
        nav.say(f"verification: {len(cands)} candidates from {len(log.sightings)} sightings: " +
                ", ".join(f"{c.id} {c.frames}f/{c.in_view}v" for c in cands[:12]))
    if active and nav is not None:
        log.phase = "verify"
        t0 = nav.sim.time
        todo = [c for c in cands if c.passive in ("strong", "weak") and
                (c.similarity is None or c.similarity >= cfg.similar_min)][:cfg.max_revisits]
        if todo:
            todo.sort(key=lambda c: -priority(c))
            nav.say("revisiting the most vinyl-like first: " + ", ".join(
                f"{c.id} {c.similarity if c.similarity is None else round(c.similarity, 2)}" for c in todo))
        while todo and nav.sim.time - t0 < max_time:
            here = nav.sim.state().position[:2]
            # most vinyl-like and best-seen first; among near-equals the nearer one (0.03 per metre)
            c = max(todo, key=lambda c: priority(c) - 0.03 * np.linalg.norm(c.xyz[:2] - here))
            todo.remove(c)
            c.revisit = revisit(nav, det, log, c, out_dir, cfg)
        log.phase = "explore"
    for c in cands:
        decide(c, cfg)
    write_outputs(cands, log, out_dir)
    return cands


# ---------------------------------------------------------------------- outputs
def verified_map(cands, pmap, grid=None, min_object_obs=3):
    """POIMap with the confirmed + probable stains and the objects seen at least min_object_obs times
    (inside the mapped area)."""
    out = POIMap()
    for c in cands:
        if c.verdict in ("confirmed", "probable"):
            p = out.add("stain", "stain", c.xyz, c.surface, c.normal,
                        size=max(s.area_cm2 for s in c.sightings), conf=1.0)
            p.n_obs = c.frames + (c.revisit or {}).get("photos_detected", 0)
            p.notes = f"{c.id}: {c.verdict}"
    for o in pmap.objects():
        if o.n_obs < min_object_obs:
            continue
        if grid is not None:
            r, cc = grid.to_cell(o.xy)
            if not grid.inside(r, cc):
                continue
        q = out.add("object", o.label, o.xyz, conf=o.conf)
        q.n_obs = o.n_obs
    return out


def write_outputs(cands, log, out_dir):
    out = Path(out_dir)
    for c in cands:                                      # every photo of a candidate in its own folder
        folder = out / "evidence" / c.id
        folder.mkdir(parents=True, exist_ok=True)
        for s in c.sightings:
            if s.crop and (out / s.crop).exists():
                shutil.copy(out / s.crop, folder / Path(s.crop).name)
    summary = {}
    for c in cands:
        summary[c.verdict] = summary.get(c.verdict, 0) + 1
    json.dump({"summary": summary, "candidates": [c.to_dict() for c in cands]},
              open(out / "verification.json", "w"), indent=1, default=float)
    log.save(out / "sightings.json")
    (out / "report.html").write_text(report_html(cands))


def report_html(cands, max_thumbs=12):
    colour = {"confirmed": "#1b7f3b", "probable": "#5b8c1b", "unconfirmed": "#b07d00", "rejected": "#a33"}
    rows = []
    for c in cands:
        crops = sorted(c.sightings, key=lambda s: -s.area_cm2)[:max_thumbs]
        thumbs = "".join(f'<a href="{html.escape(s.crop)}"><img src="{html.escape(s.crop)}" '
                         f'title="t={s.t:.1f}s from ({s.cam_xy[0]:.1f},{s.cam_xy[1]:.1f})"></a>' for s in crops)
        rv = "".join(f'<a href="{html.escape(p)}"><img class="big" src="{html.escape(p)}"></a>'
                     for p in (c.revisit or {}).get("photos", [])[:6])
        rows.append(
            f'<section><h2><span style="background:{colour.get(c.verdict, "#555")}">{c.verdict}</span> {c.id} '
            f'at ({c.xyz[0]:.2f}, {c.xyz[1]:.2f}) m, {html.escape(c.surface)}</h2>'
            f'<p>{html.escape(c.reason)}. Rank {c.rank} of {len(cands)} (vinyl-likeness x photos){"" if c.similarity is None else f", similarity {c.similarity:.2f}"}. Detected in {c.frames} of '
            f'{c.in_view} frames it was in view, from {c.viewpoints} viewpoints.</p>'
            f'<div class="t">{thumbs}</div>' + (f'<p>Revisit photos (magenta cross = where the spot should be):</p>'
                                               f'<div class="t">{rv}</div>' if rv else "") + '</section>')
    css = ("body{font:14px sans-serif;margin:2em;max-width:1200px}h2{font-size:16px}h2 span{color:#fff;"
           "padding:2px 8px;border-radius:4px}img{height:72px;margin:2px;border:1px solid #ccc}img.big{height:150px}"
           "section{border-top:1px solid #ddd;padding:8px 0}")
    summ = ", ".join(f"{sum(c.verdict == v for c in cands)} {v}" for v in ("confirmed", "probable", "unconfirmed",
                                                                         "rejected"))
    return (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Stain verification</title><style>{css}</style>"
            f"</head><body><h1>Stain verification</h1><p>{len(cands)} candidates: {summ}. "
            f"Map: <a href='map.png'>map.png</a></p>{''.join(rows)}</body></html>")
