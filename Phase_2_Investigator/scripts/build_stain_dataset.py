#!/usr/bin/env python3
"""Stain-segmentation dataset from the simulator: dog-camera views with pixel-exact stain masks.

    python scripts/build_stain_dataset.py --seeds 200-299 --views 60 --workers 6

For every scene, `views` renders at the dog camera's field of view and 320x240, from 0.30-0.45 m high:
half aimed at a random ground-truth stain from 0.7-3 m (positives at realistic distances), half in random
directions (house textures, red distractors, furniture: the false alarms the colour detector makes).
The mask comes from MuJoCo's segmentation render: pixels whose geom is a `stain_*` geom.
Output: datasets/stains/<scene>.npz with rgb (N, 240, 320, 3) uint8 and mask (N, 240, 320) uint8.
Only build tuning scenes (r200-r299); r300-r399 stay held out for the final test.
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "datasets/stains"


def build(scene, views, seed):
    sys.path.insert(0, str(ROOT))
    import sim_env  # noqa: F401
    from sim_env.scenario_scene import PREFIX_STAIN, load_scenario_config, open_scenario
    from sim_env.scenarios.random_sim import floor_map, write_random
    out = OUT / f"{scene}.npz"
    if out.exists():
        return scene, "exists"
    spec = str(write_random(int(scene[1:]))) if scene.startswith("r") else scene[1:]
    sim, gt = open_scenario(load_scenario_config(spec))
    try:
        stain_ids = {i for i in range(sim.model.ngeom) if (sim.model.geom(i).name or "").startswith(PREFIX_STAIN)}
        fovy = float(sim.model.cam_fovy[sim.camera_mj_id])
        fm = floor_map(gt["environment"])
        free = np.argwhere(fm["free"] & (fm["wall_dist"] > 0.25))
        stains = np.array([s["center_world"] for s in gt["stains"]]) if gt["stains"] else np.zeros((0, 3))
        rng = np.random.default_rng(seed)
        rgbs, masks = [], []
        tries = 0
        while len(rgbs) < views and tries < views * 10:
            tries += 1
            r, c = free[rng.integers(len(free))]
            pos = np.array([fm["origin"][0] + (c + 0.5) * float(fm["res"]), fm["origin"][1] + (r + 0.5) * float(fm["res"]),
                            rng.uniform(0.30, 0.45)])
            if len(stains) and rng.random() < 0.5:
                tgt = stains[rng.integers(len(stains))]
                d = np.linalg.norm(tgt[:2] - pos[:2])
                if not 0.7 <= d <= 3.0:
                    continue
                fwd = tgt - pos + rng.normal(0, 0.15, 3)          # not always centred
            else:
                yaw, pitch = rng.uniform(-np.pi, np.pi), np.radians(rng.uniform(-35, 15))
                fwd = np.array([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), np.sin(pitch)])
            f, seg = sim.render_camera(pos, fwd, fovy=fovy, width=320, height=240, depth=False, segmentation=True)
            rgbs.append(f.rgb)
            masks.append(np.isin(seg, list(stain_ids)).astype(np.uint8))
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, rgb=np.array(rgbs), mask=np.array(masks))
        frac = float(np.mean([m.mean() for m in masks]))
        return scene, f"{len(rgbs)} views, stain pixels {frac:.2%}, with stains {np.mean([m.any() for m in masks]):.0%}"
    finally:
        sim.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", default="200-299")
    ap.add_argument("--views", type=int, default=60)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.seeds.split("-"))
    if hi >= 300:
        raise SystemExit("r300-r399 are the held-out test scenes: don't train on them")
    scenes = [f"r{s}" for s in range(lo, hi + 1) if (ROOT / f"sim_env/build/scenarios/r{s}/ground_truth.json").exists()]
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(build, s, a.views, 1000 + i) for i, s in enumerate(scenes)]
        for i, f in enumerate(as_completed(futs), 1):
            try:
                scene, msg = f.result()
            except Exception as e:                      # noqa: BLE001
                scene, msg = "?", f"FAILED {type(e).__name__}: {e}"
            print(f"[{i}/{len(scenes)}] {scene}: {msg}", flush=True)


if __name__ == "__main__":
    main()
