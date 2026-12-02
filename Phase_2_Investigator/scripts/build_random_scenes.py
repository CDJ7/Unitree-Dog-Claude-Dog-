#!/usr/bin/env python3
"""Build many seeded random scenes (ground truth + spatter) in parallel, without opening the simulator.

    python scripts/build_random_scenes.py --seeds 200-399 --workers 8

Used for the crime-path train / test split (evaluation/run_crime_path_eval.py --split). Scenes land in
sim_env/build/scenarios/r<seed>/ (gitignored); already built seeds are skipped.
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build(seed):
    sys.path.insert(0, str(ROOT))
    import sim_env  # noqa: F401
    from sim_env.scenario_scene import build_scenario, load_scenario_config
    from sim_env.scenarios.random_sim import write_random
    if (ROOT / f"sim_env/build/scenarios/r{seed}/ground_truth.json").exists():
        return seed, "exists"
    try:
        build_scenario(load_scenario_config(str(write_random(seed))), verbose=False)
        return seed, "built"
    except Exception as e:                      # noqa: BLE001 - one bad seed must not stop the batch
        return seed, f"FAILED {type(e).__name__}: {e}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", default="200-399", help="range a-b (inclusive)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.seeds.split("-"))
    done = 0
    with ProcessPoolExecutor(a.workers) as ex:
        for f in as_completed([ex.submit(build, s) for s in range(lo, hi + 1)]):
            seed, status = f.result()
            done += 1
            if status != "exists":
                print(f"[{done}/{hi - lo + 1}] r{seed}: {status}", flush=True)


if __name__ == "__main__":
    main()
