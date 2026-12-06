"""The investigation run shared by the real dog (scripts/real_mission.py) and its simulator check
(scripts/check_real_adapter.py --verify): per-frame evidence hook, checkpoints, final outputs.

    hook = EvidenceHook(det, pmap, evidence, windows, every=0.5, out_dir=out)
    nav = Navigator(sess, grid=grid, on_tick=[..., hook])
    nav.explore(...); nav.patrol(...)
    cands = verify(nav, det, evidence, out)                  # analysis/verify.py: revisit every candidate
    finish(nav, det, pmap, evidence, windows, cands, out, title)
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np

log = logging.getLogger("investigation")


def detector_kw(cfg):
    """POIDetectorConfig overrides from real_go2.yaml's `detector` section (the red-vinyl settings)."""
    kw = dict(cfg.get("detector") or {})
    if kw.get("stain_surfaces") is not None:
        kw["stain_surfaces"] = tuple(kw["stain_surfaces"])
    return kw


class EvidenceHook:
    """Navigator on_tick: every `every` s, detect stains + objects + windows in the camera frame; map the
    POIs, log every stain sighting with its photo, vote windows into the map, checkpoint the results.
    A missing / undecodable camera frame is skipped (the Wi-Fi video drops frames), never fatal."""

    def __init__(self, det, pmap, evidence, windows=None, every=0.5, out_dir=None, checkpoint_s=30.0, vcfg=None,
                 say_every_s=60.0):
        self.det, self.pmap, self.evidence, self.windows = det, pmap, evidence, windows
        self.vcfg, self.say_every_s, self._next_say = vcfg, say_every_s, time.monotonic() + say_every_s
        self.every, self.out_dir, self.checkpoint_s = every, out_dir and Path(out_dir), checkpoint_s
        self.next, self.frames, self.missed, self.errors, self.ms = 0.0, 0, 0, 0, []
        self._next_ckpt = time.monotonic() + checkpoint_s

    def __call__(self, nav):
        if nav.sim.time < self.next:
            return
        self.next = nav.sim.time + self.every
        try:
            f = nav.sim.camera()
        except RuntimeError:
            self.missed += 1
            return
        self.last_frame = f                               # for the camera check on the map (camera_freespace)
        t0 = time.perf_counter()
        try:
            stains, objs = self.det.detect_frame(f)
        except Exception as e:                        # noqa: BLE001  a bad frame must not end a long run
            self.errors += 1
            if self.errors <= 5:
                log.warning("detection failed on one frame (%s); continuing", e)
            return
        self.ms.append((time.perf_counter() - t0) * 1000)
        self.det.add_to_map(self.pmap, stains, objs)
        self.evidence.record(f, stains, nav.sim.state().position)
        if self.windows is not None:
            self.windows.observe(f, self.det.structure(objs))
        self.frames += 1
        if self.say_every_s and time.monotonic() >= self._next_say:   # live: which spots look like the vinyl
            self._next_say = time.monotonic() + self.say_every_s
            top = [r for r in self.ranking()[:5]]
            if top:
                nav.say("most vinyl-like so far: " + "; ".join(
                    f"({r['xy'][0]:.1f},{r['xy'][1]:.1f}) sim {r['similarity']} {r['photos']} photos" for r in top))
        if self.out_dir and time.monotonic() >= self._next_ckpt:
            self._next_ckpt = time.monotonic() + self.checkpoint_s
            self.checkpoint(nav)

    def checkpoint(self, nav):
        """Partial results, so a crash or a dead battery in a long run loses at most checkpoint_s."""
        try:
            self.pmap.save(self.out_dir / "pois.json")
            self.evidence.save(self.out_dir / "sightings.json")
            st = nav.sim.state()
            json.dump({"t": round(nav.sim.time, 1), "position": np.round(st.position[:2], 2).tolist(),
                       "frames": self.frames, "stain_sightings": len(self.evidence.sightings),
                       "coverage": nav.coverage.coverage(),
                       "windows": None if self.windows is None else self.windows.report(),
                       "most_vinyl_like": self.ranking()},
                      open(self.out_dir / "progress.json", "w"), indent=1, default=float)
        except Exception as e:                        # noqa: BLE001
            log.warning("checkpoint failed: %s", e)

    def ranking(self):
        """The candidates so far, most vinyl-like first (scored as each photo comes in)."""
        from analysis.verify import live_ranking
        try:
            return live_ranking(self.evidence, self.vcfg)
        except Exception as e:                        # noqa: BLE001
            log.warning("live ranking failed: %s", e)
            return []

    def stats(self):
        return {"frames": self.frames, "frames_missed": self.missed, "detection_errors": self.errors,
                "detect_ms_median": round(float(np.median(self.ms)), 1) if self.ms else None}


def finish(nav, det, pmap, evidence, windows, cands, out_dir, title, extra=None, crime_path=True):
    """Reconstruction on the verified stains, map, JSON outputs. Returns the reconstruction. crime_path=False
    (red-vinyl search, no crime to reconstruct) leaves the attack spot / trail off the map."""
    from analysis.crime_path import reconstruct
    from analysis.verify import verified_map
    from scripts.crime_mission import draw
    out = Path(out_dir)
    vmap = verified_map(cands, pmap, nav.grid)
    win = windows.window_cells() if windows is not None else np.zeros(nav.grid.shape, bool)
    rr, cc = np.nonzero(nav.grid.occupied() & ~win)            # walls for "slumped against the wall": not glass
    rec = reconstruct(vmap, walls_xy=nav.grid.to_xy(rr, cc))
    pmap.save(out / "pois_all.json")                           # every raw POI, unverified
    g = nav.grid                                               # the occupancy grid, to see later why it stopped
    np.savez_compressed(out / "map_grid.npz", logodds=g.logodds, seen=g.seen, origin=g.origin, res=g.res,
                        free=g.free(), occupied=g.occupied(),
                        path=np.array([(x, y) for _, x, y, _ in nav.log.path], float).reshape(-1, 2))
    vmap.save(out / "pois.json")                               # verified stains + repeatedly seen objects
    res = {"reconstruction": rec.to_dict(),
           "verification": {v: sum(c.verdict == v for c in cands)
                            for v in ("confirmed", "probable", "unconfirmed", "rejected")},
           "windows": None if windows is None else windows.report(),
           "navigation": {k: v for k, v in nav.report().items() if k not in ("goals", "collisions")}}
    res.update(extra or {})
    json.dump(res, open(out / "reconstruction.json", "w"), indent=1, default=float)
    draw(nav, None, vmap, rec if crime_path else None, out / "map.png", title, windows=windows, candidates=cands)
    return rec
