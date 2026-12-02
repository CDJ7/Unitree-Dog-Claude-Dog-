#!/usr/bin/env python3
"""Run crime_mission.py on many scenes in parallel and summarise the end-to-end errors (detection included).

    python scripts/batch_missions.py --seeds 200-219 --workers 4          # tuning scenes
    python scripts/batch_missions.py --seeds 300-399 --workers 4          # held-out test scenes (report only)

Each mission writes outputs/mission/r<seed>/; the summary goes to outputs/mission/summary_<seeds>.json.
Keep --workers <= 4 on a 12 GB GPU (each process loads its own YOLO-World).
"""
import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def run(seed, extra):
    out = ROOT / f"outputs/mission/r{seed}"
    log = out.with_suffix(".log")
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(ROOT / "scripts/crime_mission.py"), "--random", str(seed), "--out", str(out), *extra]
    with open(log, "w") as f:
        code = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT)
    try:
        r = json.load(open(out / "reconstruction.json"))
    except (OSError, ValueError):
        return seed, {"failed": code, "log": str(log)}
    gt = json.load(open(ROOT / f"sim_env/build/scenarios/r{seed}/ground_truth.json"))
    r["floor_only"] = not any(c["surface_kind"] != "floor" and c["center"][2] > 0.3 for c in gt["clusters"])
    return seed, r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", default="200-219")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("extra", nargs="*", help="passed to crime_mission.py (after --)")
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.seeds.split("-"))
    res = {}
    with ThreadPoolExecutor(a.workers) as ex:
        for f in as_completed([ex.submit(run, s, a.extra) for s in range(lo, hi + 1)]):
            seed, r = f.result()
            res[seed] = r
            e = r.get("errors_m")
            print(f"r{seed}: " + (f"attack {e['attack']:.2f} final {e['final']:.2f} best {e['best_final']:.2f} m, "
                                   f"contact episodes {r['navigation'].get('contact_episodes', '?')}" if e else
                                   f"no reconstruction ({r.get('failed', 'no stains found')})"), flush=True)
    ok = [r for r in res.values() if r.get("errors_m")]
    print(f"\n{len(ok)}/{len(res)} missions produced a reconstruction")
    for name, g in (("ALL", ok), ("wall spatter", [r for r in ok if not r["floor_only"]]),
                    ("floor only", [r for r in ok if r["floor_only"]])):
        if g:
            e = {k: np.array([r["errors_m"][k] for r in g]) for k in ("attack", "final", "best_final")}
            print(f"{name:13s} n={len(g):3d}  attack {e['attack'].mean():.2f} m ({np.mean(e['attack'] < 1):.0%} <1 m)  "
                  f"final {e['final'].mean():.2f}  best final {e['best_final'].mean():.2f} ({np.mean(e['best_final'] < 1):.0%} <1 m)")
    eps = [r["navigation"].get("contact_episodes", 0) for r in ok]
    print(f"contact episodes: {sum(eps)} in {sum(e > 0 for e in eps)}/{len(ok)} missions")
    json.dump({str(k): v for k, v in res.items()}, open(ROOT / f"outputs/mission/summary_{a.seeds}.json", "w"),
              indent=1, default=float)


if __name__ == "__main__":
    main()
