#!/usr/bin/env python3
"""Score the crime-path reconstruction against sim ground truth (victim's attack and final positions).

    python evaluation/run_crime_path_eval.py                       # every built scene in sim_env/build/scenarios
    python evaluation/run_crime_path_eval.py --pois outputs/mission/s5/pois.json --gt s5_simple_room_bat

Without --pois the input is the ground-truth stain clusters (a perfect detector), which isolates the
reasoning from detection errors. Errors are xy distances in metres.
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.crime_path import CrimePathConfig, reconstruct  # noqa: E402
from analysis.poi_map import POIMap, dist_xy  # noqa: E402

BUILD = ROOT / "sim_env/build/scenarios"


def victim(gt):
    v = [m for m in gt["mannequins"] if m.get("role") == "victim"]
    if not v:
        return None
    v = v[0]
    return tuple(v.get("event_position") or v["position"]), tuple(v["position"])


_WALLS = {}


def walls_for(env):
    """Wall / tall-obstacle points (what a victim can sit against) from the scene's floor map, cached per env."""
    if env not in _WALLS:
        import sim_env  # noqa: F401
        from sim_env.scenarios.random_sim import floor_map
        fm = floor_map(env)
        i, j = np.nonzero(fm["tall"])
        _WALLS[env] = np.column_stack((fm["origin"][0] + j * float(fm["res"]), fm["origin"][1] + i * float(fm["res"])))
    return _WALLS[env]


SPLITS = {"hand": lambda s: s.startswith("s"),
          "tune": lambda s: s.startswith("r") and 200 <= int(s[1:]) < 300,
          "test": lambda s: s.startswith("r") and 300 <= int(s[1:]) < 400,
          "all": lambda s: True}


def score(gt, pmap, cfg=None, use_walls=True):
    truth = victim(gt)
    if truth is None:
        return None
    rec = reconstruct(pmap, cfg, walls_for(gt["environment"]) if use_walls else None)
    if rec.attack is None:
        return {"scenario": gt["scenario_id"], "attack_err": np.nan, "final_err": np.nan, "best_final_err": np.nan}
    fe = [dist_xy(h.xy, truth[1]) for h in rec.finals]
    return {"scenario": gt["scenario_id"], "attack_err": dist_xy(rec.attack.xy, truth[0]),
            "final_err": fe[0], "best_final_err": min(fe), "n_finals": len(fe), "rec": rec}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pois", help="a POI map (pois.json) from a mission instead of ground-truth clusters")
    ap.add_argument("--gt", help="scenario id for --pois")
    ap.add_argument("--verbose", action="store_true", help="print each reconstruction summary")
    ap.add_argument("--split", choices=list(SPLITS), default="hand",
                    help="hand = the 5 hand-made scenes; tune = r200-r299 (for tuning); test = r300-r399 (held out: "
                         "report only); all = every built scene")
    ap.add_argument("--no-walls", action="store_true", help="reconstruct without the wall map")
    ap.add_argument("--quiet", action="store_true", help="only the summary lines")
    ap.add_argument("--out", help="write the table as JSON here")
    a = ap.parse_args()

    rows = []
    if a.pois:
        gt = json.load(open(BUILD / a.gt / "ground_truth.json"))
        rows.append(score(gt, POIMap.load(a.pois), use_walls=not a.no_walls))
    else:
        for f in sorted(glob.glob(str(BUILD / "*/ground_truth.json"))):
            if not SPLITS[a.split](Path(f).parent.name):
                continue
            gt = json.load(open(f))
            r = score(gt, POIMap.from_ground_truth(gt), use_walls=not a.no_walls)
            if r:
                r["floor_only"] = not any(c["surface_kind"] != "floor" and c["center"][2] > 0.3 for c in gt["clusters"])
                rows.append(r)
    if not a.quiet:
        print(f"{'scenario':28s} {'attack m':>8s} {'final m':>8s} {'best of finals m':>16s}")
    for r in ([] if a.quiet else rows):
        print(f"{r['scenario']:28s} {r['attack_err']:8.2f} {r['final_err']:8.2f} {r['best_final_err']:16.2f}")
        if a.verbose and "rec" in r:
            for line in r["rec"].summary():
                print("    " + line)
    keys = ("attack_err", "final_err", "best_final_err")
    ok = [r for r in rows if not np.isnan(r["attack_err"])]
    groups = [("ALL", ok), ("wall spatter", [r for r in ok if not r.get("floor_only")]),
              ("floor only", [r for r in ok if r.get("floor_only")])]
    print(f"{'':28s} {'n':>4s} {'attack m':>8s} {'final m':>8s} {'best final m':>12s} {'attack<1m':>9s} {'best<1m':>8s}")
    for name, g in groups:
        if g:
            m = [np.mean([r[k] for r in g]) for k in keys]
            print(f"{name:28s} {len(g):4d} {m[0]:8.2f} {m[1]:8.2f} {m[2]:12.2f} "
                  f"{np.mean([r['attack_err'] < 1 for r in g]):9.0%} {np.mean([r['best_final_err'] < 1 for r in g]):8.0%}")
    if len(ok) < len(rows):
        print(f"({len(rows) - len(ok)} scene(s) with no stains skipped)")
    if a.out:
        json.dump([{k: v for k, v in r.items() if k != "rec"} for r in rows], open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
