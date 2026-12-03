#!/usr/bin/env python3
"""Crime-dog mission (sim): map an unknown room, collect points of interest, reconstruct the crime path.

    python scripts/crime_mission.py --scenario 5                  # headless, outputs/mission/<id>/
    python scripts/crime_mission.py --random 103 --explore 300 --patrol 200
    python scripts/crime_mission.py --scenario 5 --no-objects     # stains only (no YOLO / GPU)

1. Frontier exploration with the LiDAR (navigation/explorer.py), then a camera-coverage patrol so the camera
   sees every reachable wall and floor surface. The safety layer is active the whole time.
2. Every --every seconds the front camera frame goes through perception/poi_detector.py (stain regions +
   YOLO-World objects on the GPU), placed in the world with depth, merged into a POIMap.
3. analysis/crime_path.py turns the POI map into: likely attack spot, likely final location(s), trail.
4. Outputs: pois.json, reconstruction.json, map.png (map + POIs + reconstructed path, ground truth for
   comparison), and the errors against ground truth (sim only; the dog never sees it).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import sim_env  # noqa: E402,F401  (first: picks the offscreen GL backend before mujoco loads)

from analysis.crime_path import reconstruct  # noqa: E402
from analysis.poi_map import POIMap, dist_xy  # noqa: E402
from navigation.explorer import Navigator  # noqa: E402
from navigation.plots import plot_map  # noqa: E402
from perception.poi_detector import POIDetector, POIDetectorConfig  # noqa: E402
from sim_env.launch import add_sim_args, session_from_args  # noqa: E402


class POIHook:
    """Navigator on_tick callback: detect POIs in the camera frame every `every` seconds of sim time."""

    def __init__(self, det, pmap, every=0.5):
        self.det, self.pmap, self.every = det, pmap, every
        self.next, self.frames, self.ms = 0.0, 0, []

    def __call__(self, nav):
        if nav.sim.time < self.next:
            return
        self.next = nav.sim.time + self.every
        f = nav.sim.camera()
        t0 = time.perf_counter()
        stains, objs = self.det.detect_frame(f)
        self.ms.append((time.perf_counter() - t0) * 1000)
        self.det.add_to_map(self.pmap, stains, objs)
        self.frames += 1


def draw(nav, gt, pmap, rec, path, title, windows=None, candidates=None):
    """candidates: analysis/verify.py results (drawn with their verdicts instead of pmap's stains);
    windows: navigation/windows.py WindowMap (window cells in blue)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 8))
    plot_map(nav, None, title=title, ax=ax)
    if windows is not None:
        w = nav.grid.to_xy(*np.nonzero(windows.window_cells()))
        if len(w):
            ax.plot(w[:, 0], w[:, 1], "s", color="tab:blue", ms=3, label="window / glass (camera)")
    style = {"confirmed": ("o", "red", "red"), "probable": ("o", "red", "none"),
             "unconfirmed": ("o", "orange", "none"), "rejected": ("x", "gray", "gray")}
    for v in ("rejected", "unconfirmed", "probable", "confirmed"):
        cs = [c for c in candidates or [] if c.verdict == v]
        for i, c in enumerate(cs):
            m, col, face = style[v]
            ax.plot(*c.xyz[:2], m, color=col, mfc=face, ms=9, mew=2, label=f"stain: {v}" if i == 0 else None)
            if v != "rejected":
                ax.annotate(f"{c.id} ({c.frames})", c.xyz[:2], fontsize=7, color=col, xytext=(4, -9),
                            textcoords="offset points")
    for p in ([] if candidates is not None else pmap.stains()):
        ax.plot(*p.xy, "o", ms=3 + min(p.size, 80) ** 0.5, mfc="none",
                color={"wall": "red", "floor": "darkred", "furniture": "orangered"}.get(p.surface, "gray"))
    for p in pmap.objects():
        ax.plot(*p.xy, "D", color="tab:cyan", ms=6)
        ax.annotate(p.label, p.xy, fontsize=7, color="teal", xytext=(3, 3), textcoords="offset points")
    if rec is not None and rec.attack:
        if rec.trail:
            t = np.array([rec.attack.xy] + rec.trail)
            ax.plot(t[:, 0], t[:, 1], ":", color="black", lw=1.5, label="trail")
        ax.plot(*rec.attack.xy, "*", color="black", ms=18, label="attack (reconstructed)")
        for i, h in enumerate(rec.finals):
            ax.plot(*h.xy, "X", color="black" if i == 0 else "gray", ms=13,
                    label=f"final ({h.name})")
            ax.annotate("", h.xy, rec.attack.xy, arrowprops=dict(arrowstyle="->", color="black" if i == 0 else "gray"))
    v = [m for m in (gt or {}).get("mannequins", []) if m.get("role") == "victim"]
    if v:
        v = v[0]
        ax.plot(*(v.get("event_position") or v["position"]), "*", color="magenta", ms=14, mfc="none",
                mew=2, label="attack (truth)")
        ax.plot(*v["position"][:2], "X", color="magenta", ms=12, mfc="none", mew=2, label="final (truth)")
    ax.legend(loc="upper right", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = add_sim_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--explore", type=float, default=400.0, help="max sim seconds of frontier exploration")
    ap.add_argument("--patrol", type=float, default=300.0, help="max sim seconds of camera patrol")
    ap.add_argument("--every", type=float, default=0.5, help="detect POIs every this many sim seconds")
    ap.add_argument("--no-objects", action="store_true", help="stains only (no YOLO-World)")
    ap.add_argument("--driver", default="auto",
                    help="local driver: auto (TD7 policy weights/td7_driver.pt if present, else pursuit), pursuit, "
                         "or td7:<path> (learned, trained on the GPU: navigation/rl/train_td7.py)")
    ap.add_argument("--out", help="output folder (default outputs/mission/<scenario id>)")
    a = ap.parse_args()

    sim, gt = session_from_args(a)
    sid = gt["scenario_id"] if gt else "env"
    out = Path(a.out or ROOT / "outputs/mission" / sid)
    out.mkdir(parents=True, exist_ok=True)
    det = POIDetector(POIDetectorConfig(use_objects=not a.no_objects))
    pmap = POIMap()
    hook = POIHook(det, pmap, a.every)
    nav = Navigator(sim, on_tick=[hook])
    if a.driver == "auto":
        a.driver = f"td7:{ROOT / 'weights/td7_driver.pt'}" if (ROOT / "weights/td7_driver.pt").exists() else "pursuit"
    if a.driver.startswith("td7:"):
        from navigation.rl.driver import LearnedDriver

        def floor_stains():                      # confirmed floor stains: no-step zones for the policy
            st = [p for p in pmap.stains("floor") if p.n_obs >= 3]
            return np.array([(*p.xy, float(np.clip(np.sqrt(p.size / np.pi) / 100, 0.05, 0.4))) for p in st]
                            ).reshape(-1, 3)
        nav.driver = LearnedDriver(a.driver[4:], det.device or "cpu", floor_stains)
    wall0 = time.time()
    t0 = sim.time
    nav.explore(max_time=a.explore)
    if a.patrol > 0:
        nav.patrol(max_time=a.patrol)
    rep = nav.report(t0, wall0)
    rr, cc = np.nonzero(nav.grid.occupied())
    walls = nav.grid.to_xy(rr, cc)                      # walls + furniture seen by the LiDAR
    rec = reconstruct(pmap, walls_xy=walls)
    episodes, last = 0, {}                               # touches of one object within 2 s = one contact episode
    for c in nav.log.collisions:
        if c.t - last.get(c.other, -1e9) > 2.0:
            episodes += 1
        last[c.other] = c.t
    rep["contact_episodes"] = episodes

    pmap.save(out / "pois.json")
    result = {"scenario": sid, "driver": a.driver, "wall_time_s": round(time.time() - wall0, 1), "frames": hook.frames,
              "detect_ms_median": round(float(np.median(hook.ms)), 1) if hook.ms else None,
              "n_stain_pois": len(pmap.stains()), "objects": sorted({p.label for p in pmap.objects()}),
              "navigation": {k: v for k, v in rep.items() if k not in ("goals", "collisions")},
              "reconstruction": rec.to_dict()}
    v = [m for m in (gt or {}).get("mannequins", []) if m.get("role") == "victim"]
    if v and rec.attack:
        v = v[0]
        attack_t = v.get("event_position") or v["position"]
        result["errors_m"] = {"attack": round(dist_xy(rec.attack.xy, attack_t), 2),
                              "final": round(dist_xy(rec.finals[0].xy, v["position"]), 2),
                              "best_final": round(min(dist_xy(h.xy, v["position"]) for h in rec.finals), 2)}
    json.dump(result, open(out / "reconstruction.json", "w"), indent=1, default=float)
    draw(nav, gt, pmap, rec, out / "map.png", f"{sid}: points of interest and reconstructed crime path")
    print("\n".join(rec.summary()))
    print(json.dumps({k: result[k] for k in ("frames", "detect_ms_median", "n_stain_pois", "objects")}))
    if "errors_m" in result:
        print("errors vs ground truth (m):", result["errors_m"])
    print("navigation:", {k: rep[k] for k in ("sim_time_s", "path_length_m", "camera_coverage", "n_collisions", "contact_episodes")},
          "| wrote", out)


if __name__ == "__main__":
    main()
