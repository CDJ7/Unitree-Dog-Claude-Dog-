#!/usr/bin/env python3
"""How well does a camera WITHOUT depth place stain detections? (Simulation check for C3 on the real Go2.)

    python scripts/validate_ground_projection.py                  # the 5 hand-made scenarios, 40 views each
    python scripts/validate_ground_projection.py --scenarios 1 --views 10

For each scenario it renders dog-like 1280x720 views (camera 0.41 m above the floor, level, looking at a
stain cluster from 0.6-4 m, as the Go2's front camera would), runs the stain detector, and compares for every
detected stain region:
- the DEPTH position (the current simulation C3 path: the region's pixels back-projected with rendered depth),
- with the NO-DEPTH position from perception/ground_projection.locate(): the floor plane, or the LiDAR for
  walls/furniture. The LiDAR is emulated with MuJoCo ray casts from 0.30 m (1 deg azimuth, 2 deg elevation from
  -10 to +60 deg, obstacle points 5 cm or more above the floor, as the real session keeps).
It also measures how much a camera pitch error of 1 / 2 deg or a height error of 2 cm moves floor positions:
the real dog's accuracy depends on the Session 0 calibration (camera.json).
Writes outputs/ground_projection/validation.json (copy quoted results to docs/media/stage_c/).
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import sim_env  # noqa: E402,F401

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

W, H, HFOV = 1280, 720, 100.0                     # as scripts/investigate.py (the detector's training view)
FOVY = float(np.degrees(2 * np.arctan(np.tan(np.radians(HFOV / 2)) * H / W)))
CAM_H, LIDAR_H = 0.41, 0.30
BANDS = [(0.6, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 5.0)]


def emulated_lidar(sim, xy, yaw):
    """Obstacle points (N, 3) seen from (xy, LIDAR_H): MuJoCo ray casts over the front 140 deg."""
    m, d = sim.model, sim.data
    o = np.array([xy[0], xy[1], LIDAR_H])
    groups = np.array([1, 1, 1, 0, 0, 0], np.uint8)
    gid = np.zeros(1, np.int32)
    pts = []
    for el in np.radians(np.arange(-10, 61, 2)):
        for az in yaw + np.radians(np.arange(-70, 71, 1)):
            v = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
            t = mujoco.mj_ray(m, d, o, v, groups, 1, -1, gid)
            if 0 < t < 8.0:
                p = o + t * v
                if p[2] >= 0.05:
                    pts.append(p)
    return np.array(pts) if pts else np.zeros((0, 3))


def stats(e, dist):
    e, dist = np.asarray(e), np.asarray(dist)
    out = {"n": int(len(e))}
    if len(e):
        out.update(median_m=round(float(np.median(e)), 3), p90_m=round(float(np.percentile(e, 90)), 3))
    out["by_distance"] = {f"{a}-{b} m": ({"n": int(m.sum()), "median_m": round(float(np.median(e[m])), 3),
                                          "p90_m": round(float(np.percentile(e[m], 90)), 3)} if m.any() else {"n": 0})
                          for a, b in BANDS for m in [(dist >= a) & (dist < b)]}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenarios", nargs="*", default=["1", "2", "3", "4", "5"])
    ap.add_argument("--views", type=int, default=40, help="views per scenario")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "outputs/ground_projection/validation.json"))
    a = ap.parse_args()
    from perception.ground_projection import camera_pose, floor_points, locate, region_pixels
    from perception.stain_detector import StainDetector
    from sim_env.scenario_scene import load_scenario_config, open_scenario
    from sim_env.scenarios.random_sim import floor_map
    from training.build_coco_dataset import sample_pose
    det = StainDetector(use_depth=True)
    rng = np.random.default_rng(a.seed)
    rows = []
    t0 = time.time()
    for spec in a.scenarios:
        scn = load_scenario_config(spec)
        sim, gt = open_scenario(scn)
        try:
            fm = floor_map(scn["environment"])
            q = sim.controller.base_qpos
            sim.data.qpos[q:q + 3] = [50.0, 50.0, 0.3]              # the robot out of the way
            mujoco.mj_forward(sim.model, sim.data)
            made = tries = 0
            while made < a.views and tries < a.views * 60:
                tries += 1
                pose = sample_pose(sim, gt, scn, fm, rng, "stain")
                if pose is None:
                    continue
                cam, fwd, _ = pose
                tgt = cam + fwd
                xy, yaw = cam[:2], float(np.arctan2(fwd[1], fwd[0]))
                dist0 = float(np.hypot(*(tgt[:2] - xy)))
                if not 0.6 <= dist0 <= 4.0:
                    continue
                T = camera_pose(xy, CAM_H, yaw, 0.0)                  # the dog's camera: level, 0.41 m
                frame = sim.render_camera(T[:3, 3], T[:3, 2], fovy=FOVY, width=W, height=H, depth=True,
                                          frame_id="validate")
                hits = [r for r in det.regions(frame) if r.prob >= det.threshold and r.xyz is not None]
                if not hits:
                    continue
                made += 1
                lid = emulated_lidar(sim, xy, yaw)
                for r in hits:
                    n = r.normal if r.normal is not None else np.array([0, 0, 1.0])
                    truth = np.asarray(r.xyz, float)
                    surf = "floor" if abs(n[2]) > 0.9 and truth[2] < 0.05 else ("wall" if abs(n[2]) < 0.35 else "raised")
                    u, v = region_pixels(r)
                    p, _, how = locate(frame.K, frame.T_world_cam, u, v, lidar_world=lid)
                    row = {"scenario": scn["id"], "surface": surf, "dist": float(np.hypot(*(truth[:2] - xy))),
                           "height": float(truth[2]), "method": how,
                           "err": None if p is None else float(np.linalg.norm(p - truth))}
                    if surf == "floor":
                        fp = floor_points(frame.K, frame.T_world_cam, u, v)
                        ok = np.isfinite(fp[:, 0])
                        row["floor_err"] = float(np.linalg.norm(np.median(fp[ok], 0) - truth)) if ok.any() else None
                        for name, Tp in (("pitch1", camera_pose(xy, CAM_H, yaw, np.radians(1))),
                                         ("pitch2", camera_pose(xy, CAM_H, yaw, np.radians(2))),
                                         ("height2cm", camera_pose(xy, CAM_H + 0.02, yaw, 0.0))):
                            fq = floor_points(frame.K, Tp, u, v)       # same pixels, wrong camera model
                            okq = np.isfinite(fq[:, 0])
                            row[name] = float(np.linalg.norm(np.median(fq[okq], 0) - truth)) if okq.any() else None
                    rows.append(row)
            print(f"{scn['id']}: {made} views, {sum(r['scenario'] == scn['id'] for r in rows)} stain regions "
                  f"({time.time() - t0:.0f} s)", flush=True)
        finally:
            sim.close()
    res = {"what": "stain-region positions without camera depth (floor plane / emulated LiDAR) vs the rendered-depth "
                   "position, dog-like 1280x720 views (camera level at 0.41 m, 100 deg horizontal FOV), hand-made "
                   "scenarios; perfect camera pose and intrinsics unless stated",
           "scenarios": a.scenarios, "views_per_scenario": a.views, "detector_threshold": det.threshold,
           "regions": len(rows), "wall_s": round(time.time() - t0, 1)}
    for surf in ("floor", "wall", "raised"):
        rs = [r for r in rows if r["surface"] == surf]
        meth = {m: sum(r["method"] == m for r in rs) for m in ("floor", "lidar", "map", "none")}
        good = [r for r in rs if r["err"] is not None]
        res[surf] = {"regions": len(rs), "method_chosen": meth,
                     "locate_error": stats([r["err"] for r in good], [r["dist"] for r in good])}
        if surf == "floor":
            for k in ("floor_err", "pitch1", "pitch2", "height2cm"):
                g = [r for r in rs if r.get(k) is not None]
                res[surf][{"floor_err": "floor_plane_error", "pitch1": "floor_plane_error_pitch_off_1deg",
                           "pitch2": "floor_plane_error_pitch_off_2deg",
                           "height2cm": "floor_plane_error_height_off_2cm"}[k]] = stats([r[k] for r in g],
                                                                                        [r["dist"] for r in g])
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    for surf in ("floor", "wall", "raised"):
        s = res[surf]
        e = s["locate_error"]
        print(f"{surf:6s} {s['regions']:4d} regions, method {s['method_chosen']}, error median "
              f"{e.get('median_m')} m, p90 {e.get('p90_m')} m")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
