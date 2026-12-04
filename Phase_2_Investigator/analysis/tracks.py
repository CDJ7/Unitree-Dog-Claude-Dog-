"""Object-level tracks of stain sightings: which photos show the same mark (after go2-semantic-nav's scene graph:
associate each detection with an existing object by position, merge duplicates, keep the best estimate).

Why: one camera's floor position gets worse with range (a mark 2-3 m away lands 0.5-1.3 m off; run
20261202_175007 split one tape piece into C1-C4 and then missed it on the revisits because its position had been
set by far-away photos). Here every sighting carries an uncertainty that grows with its range; a track's position
is the inverse-variance mean, so close photos decide where a mark is; a sighting joins the track it is
statistically compatible with, else starts a new one; tracks that turn out to be compatible are merged.

A track is CONFIRMED once it was seen up close (<= close_m) and vinyl-like (similarity >= sim_confirm) in at least
`confirm_frames` photos from at least `confirm_views` distinct viewpoints: the dog confirms marks on the way past,
no separate trip back. Pure numpy; used by the real mission and by the training environment alike.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class TrackConfig:
    sigma0: float = 0.04          # position sigma (m) of a sighting at range r: sigma0 + sigma1 r + sigma2 r^2
    sigma1: float = 0.05
    sigma2: float = 0.04
    gate: float = 2.5             # join when distance <= gate x combined sigma ...
    gate_min: float = 0.15        # ... but always within this
    gate_max: float = 0.60        # ... and never beyond this (two pieces 0.6 m apart stay apart up close)
    close_m: float = 1.6
    sim_confirm: float = 0.60
    confirm_frames: int = 3
    confirm_views: int = 2
    view_bin_m: float = 0.4
    view_bin_deg: float = 30.0
    whole_m: float = 2.6          # the uncut vinyl-like photo a confirmation needs may be this far


def sighting_sigma(r, cfg):
    return cfg.sigma0 + cfg.sigma1 * r + cfg.sigma2 * r * r


@dataclass
class Track:
    id: int
    xy: np.ndarray
    w: float                                   # sum of 1/sigma^2
    members: list = field(default_factory=list)   # (frame, xy, cam_xy, range, sim, payload)
    confirmed: bool = False

    @property
    def sigma(self):
        return max(1.0 / math.sqrt(self.w), 0.03)

    @property
    def frames(self):
        return len({m[0] for m in self.members})

    @property
    def similarity(self):
        """Median similarity of its close photos (<= 1.6 m; far photos look faded), else of its closest half."""
        sims = [(m[3], m[4]) for m in self.members if m[4] is not None]
        if not sims:
            return None
        close = [s for r, s in sims if r <= 1.6]
        if len(close) >= 2:
            return float(np.median(close))
        sims.sort()
        half = sims[:max(1, (len(sims) + 1) // 2)]
        return float(np.median([s for _, s in half]))

    @property
    def nearest(self):
        return min((m[3] for m in self.members), default=math.inf)

    def priority(self):
        """Most vinyl-like and best-seen first: similarity x (1 - e^(-photos/6))."""
        s = 1.0 if self.similarity is None else self.similarity
        return s * (1.0 - math.exp(-self.frames / 6.0))


class Tracker:
    def __init__(self, cfg: TrackConfig | None = None):
        self.cfg = cfg or TrackConfig()
        self.tracks: list[Track] = []
        self._next = 0

    # ------------------------------------------------------------------ input
    def add(self, frame, xy, cam_xy, sim=None, payload=None):
        """One sighting. Returns its track."""
        xy = np.asarray(xy, float)[:2]
        cam_xy = np.asarray(cam_xy, float)[:2]
        r = float(np.linalg.norm(xy - cam_xy))
        s = sighting_sigma(r, self.cfg)
        best, best_d = None, math.inf
        for t in self.tracks:
            d = float(np.linalg.norm(t.xy - xy))
            if d <= self._gate(s, t.sigma) and d < best_d:
                best, best_d = t, d
        if best is None:
            best = Track(self._next, xy.copy(), 0.0)
            self._next += 1
            self.tracks.append(best)
        w = 1.0 / (s * s)
        best.xy = (best.xy * best.w + xy * w) / (best.w + w)
        best.w += w
        best.members.append((frame, xy, cam_xy, r, sim, payload))
        self._update_confirmed(best)
        return best

    def _gate(self, s1, s2):
        c = self.cfg
        return float(np.clip(c.gate * math.hypot(s1, s2), c.gate_min, c.gate_max))

    def merge(self):
        """Merge tracks that have become compatible (their estimates converged). Call now and then."""
        changed = True
        while changed:
            changed = False
            for i, a in enumerate(self.tracks):
                for b in self.tracks[i + 1:]:
                    if np.linalg.norm(a.xy - b.xy) <= self._gate(a.sigma, b.sigma):
                        a.xy = (a.xy * a.w + b.xy * b.w) / (a.w + b.w)
                        a.w += b.w
                        a.members += b.members
                        self.tracks.remove(b)
                        self._update_confirmed(a)
                        changed = True
                        break
                if changed:
                    break

    def _update_confirmed(self, t):
        c = self.cfg
        close = [m for m in t.members if m[3] <= c.close_m and (m[4] is None or m[4] >= c.sim_confirm)]
        frames = {m[0] for m in close}
        views = {(int(m[2][0] // c.view_bin_m), int(m[2][1] // c.view_bin_m),
                  int((math.degrees(math.atan2(t.xy[1] - m[2][1], t.xy[0] - m[2][0])) % 360) // c.view_bin_deg))
                 for m in close}
        # at least one photo that shows the whole piece (not cut off by the image edge, whose size is unknown: part
        # of a big red mat looks like a vinyl piece) and still looks like vinyl
        whole = any(not getattr(m[5], "clipped", False) and (m[4] is None or m[4] >= c.sim_confirm)
                    for m in t.members if m[3] <= c.whole_m)
        t.confirmed = len(frames) >= c.confirm_frames and len(views) >= c.confirm_views and whole

    # ----------------------------------------------------------------- output
    def promising(self, min_sim=0.40, min_frames=2):
        """Unconfirmed tracks worth a look, best first."""
        out = [t for t in self.tracks if not t.confirmed and t.frames >= min_frames and
               (t.similarity is None or t.similarity >= min_sim)]
        return sorted(out, key=lambda t: -t.priority())

    def confirmed(self):
        return [t for t in self.tracks if t.confirmed]
