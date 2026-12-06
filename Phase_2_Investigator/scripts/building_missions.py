#!/usr/bin/env python3
"""The crime-dog mission in the multi-room simulator buildings: one run per building, scored against the truth.

    python scripts/building_missions.py                       # scenarios 6-8 (apartment, office, warehouse)
    python scripts/building_missions.py --scenario 7 --mission 600 --policy heuristic
    python scripts/building_missions.py --scenario 7 --video 7  # + mission.mp4 (overhead view, camera, map)

Each run is the REAL dog's code path (real/go2_session.py behind a simulated Wi-Fi link, as in
scripts/check_real_adapter.py): the 10 cm guard, the navigator with the dog's footprint and speeds, the red-vinyl
detector, the object-level tracker and the single decision loop with the distilled policy
(weights/mission_policy.pt), then the photo-only verification. The only sim-specific settings are the camera's
vinyl calibration (sim_env/config/vinyl_sim.yaml). Outputs per building, in outputs/buildings/<scenario>/:

  lidar_map.ply / lidar_map_3d.png   3-D LiDAR map of the building (every LiDAR point, 5 cm voxels) with the
                                     points of interest and the true vinyl positions
  map.png, report.html, pois.json    the mission's 2-D map, report and verified points of interest
  mission.mp4 (with --video N)       overhead view | front camera | live map, then the result maps
  result.json                        per-mark / per-room score, false confirmations, map coverage, timing

and outputs/buildings/summary.md (+ .json) across the buildings. Runs in parallel (one process per building).
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))

import sim_env  # noqa: E402,F401

OUT = ROOT / "outputs/buildings"
SCENARIOS = {6: "s6_apartment_vinyl", 7: "s7_office_vinyl", 8: "s8_warehouse_vinyl"}
MATCH_M = 0.5                      # a point of interest within this of a vinyl piece found it


def free_floor_mask(bid, grid):
    """Cells of the grid that are walkable floor in the building (inside, not under a wall or furniture)."""
    from sim_env.buildings import BUILDINGS, _walls
    b = BUILDINGS[bid]
    rr, cc = np.indices(grid.shape)
    xy = grid.to_xy(rr.ravel(), cc.ravel()).reshape(*grid.shape, 2)
    X, Y = xy[..., 0], xy[..., 1]
    W, H = b["size"]
    m = (X > 0.05) & (X < W - 0.05) & (Y > 0.05) & (Y < H - 0.05)
    for cx, cy, sx, sy in _walls(b["walls"]):
        m &= ~((np.abs(X - cx) <= sx) & (np.abs(Y - cy) <= sy))
    for _, (cx, cy, _), (sx, sy, _), _ in b["furniture"]:
        m &= ~((np.abs(X - cx) <= sx / 2) & (np.abs(Y - cy) <= sy / 2))
    return m


def score(gt, cands, evidence, bid):
    from sim_env.buildings import room_of
    marks = gt.get("marks", [])
    rows, used = [], set()
    for m in marks:
        c = np.asarray(m["center"], float)
        near = sorted((float(np.linalg.norm(np.asarray(k.xyz[:2]) - c[:2])), k) for k in cands)
        hit = next(((d, k) for d, k in near if d <= MATCH_M and k.verdict in ("confirmed", "probable")), None)
        seen = sum(1 for s in evidence.sightings if np.linalg.norm(np.asarray(s.xyz[:2]) - c[:2]) <= MATCH_M)
        if hit:
            used.add(hit[1].id)
        rows.append({"mark": m["id"], "room": m.get("room"), "surface": m.get("surface", "floor"),
                     "xyz": np.round(c, 2).tolist(), "photos": seen,
                     "verdict": hit[1].verdict if hit else ("seen, not confirmed" if seen else "never seen"),
                     "candidate": hit[1].id if hit else None, "error_m": round(hit[0], 2) if hit else None})
    false = []
    for k in cands:
        if k.verdict != "confirmed" or k.id in used:
            continue
        if any(np.linalg.norm(np.asarray(k.xyz[:2]) - np.asarray(m["center"][:2])) <= MATCH_M for m in marks):
            continue                                  # a second candidate on a found piece: a duplicate, not false
        dd = [(float(np.hypot(*(np.asarray(d["center"][:2]) - k.xyz[:2]))), d["id"]) for d in gt.get("distractors", [])]
        near_d = min(dd) if dd else (None, None)
        false.append({"candidate": k.id, "xyz": np.round(k.xyz, 2).tolist(), "room": room_of(bid, k.xyz[:2]),
                      "nearest_distractor": near_d[1], "distractor_m": round(near_d[0], 2) if near_d[0] else None})
    rooms = {}
    for r in rows:
        d = rooms.setdefault(r["room"], {"marks": 0, "confirmed": 0, "probable": 0})
        d["marks"] += 1
        d["confirmed"] += r["verdict"] == "confirmed"
        d["probable"] += r["verdict"] == "probable"
    return rows, false, rooms


def run_one(job):
    n, a = job
    import mujoco  # noqa: F401
    import scripts.check_real_adapter as A
    from analysis.lidar_map import LidarMap3D, LidarMapHook
    from analysis.poi_map import POIMap
    from analysis.tracks import Tracker
    from analysis.verify import EvidenceLog, VerifyConfig, verify
    from navigation.explorer import Navigator
    from navigation.local import SafetyConfig, SafetyLayer
    from navigation.mission_policy import load_policy, run_mission
    from navigation.occupancy import OccupancyGrid
    from navigation.velocity import SpeedLimits
    from navigation.windows import WindowMap
    from perception.poi_detector import POIDetector, POIDetectorConfig
    from real.investigation import EvidenceHook, detector_kw, finish
    from sim_env.buildings import BUILDINGS
    from sim_env.scenario_scene import load_scenario_config, open_scenario

    scn = load_scenario_config(n)
    bid = scn["environment"]
    out = OUT / scn["id"]
    if out.exists():
        import shutil
        shutil.rmtree(out)
    out.mkdir(parents=True)
    sim, gt = open_scenario(scn)
    A._late_imports()
    cfg = yaml.safe_load(open(ROOT / "real/real_go2.yaml"))
    simcal = yaml.safe_load(open(ROOT / "sim_env/config/vinyl_sim.yaml"))
    cfg["detector"].update(simcal["detector"])
    cfg["camera"].update(simcal.get("camera", {}))
    cfg["verify"].update(simcal["verify"])
    g = yaml.safe_load(open(REPO / "go2_stream/config.yaml"))["proximity_guard"]
    body_h = float(sim.state().position[2])
    cfg["world"]["body_height_m"] = body_h
    sess = A.sim_driven_session(A.SimLink(sim), A.SimWifiLidar(sim, body_h), cfg, g)

    W, H = BUILDINGS[bid]["size"]
    grid = OccupancyGrid(origin=(-0.8, -0.8), size=(W + 1.6, H + 1.6))
    vcfg = VerifyConfig(**cfg["verify"])
    evidence = EvidenceLog(out, mark=vcfg.mark)
    tracker = evidence.tracker = Tracker()
    pmap = POIMap()
    det = POIDetector(POIDetectorConfig(use_objects=False, **detector_kw(cfg)))
    windows = WindowMap(grid)
    hook = EvidenceHook(det, pmap, evidence, windows, 0.5, out, vcfg=vcfg, say_every_s=0)
    lmap = LidarMap3D()
    lhook = LidarMapHook(lmap, every=0.5)
    safety = SafetyLayer(SafetyConfig(half_length=max(g["body_front_m"], g["body_rear_m"]),
                                      half_width=g["body_half_width_m"], corridor_margin=0.0,
                                      stop_dist=g["gap_m"] + 0.02, slow_dist=g["gap_m"] + 0.35))
    lim = cfg["limits"]
    video = None
    if a.video and n in a.video:
        from analysis.mission_video import MissionVideo
        video = MissionVideo(sim, out / "mission.mp4", truth=[m["center"] for m in gt.get("marks", [])],
                             title=BUILDINGS[bid]["label"])
    nav = Navigator(sess, grid=grid, on_tick=[hook, lhook] + ([video.hook(tracker)] if video else []), safety=safety,
                    tight_radius=g["body_half_width_m"] + g["gap_m"] + 0.01, holonomic=True,
                    limits=SpeedLimits(vx=lim["vx"], vy=lim["vy"], wz=lim["wz"]))
    cov = cfg.get("coverage", {})
    if cov:
        from navigation.coverage import CameraCoverage
        nav.coverage = CameraCoverage(grid, hfov_deg=cfg["camera"]["hfov_deg"], max_range=cov.get("max_range", 3.0),
                                      floor_range=tuple(cov.get("floor_range", (0.7, 2.5))))
    spec = a.policy or (str(ROOT / "weights/mission_policy.pt") if (ROOT / "weights/mission_policy.pt").exists()
                        else "heuristic")
    t0, ts0 = time.time(), nav.sim.time
    from navigation.mission_policy import OptionConfig
    ocfg = OptionConfig(min_camera_floor=a.min_camera[0], min_camera_surfaces=a.min_camera[1],
                        stop_with_frontiers=not a.explore_all)
    if a.wall_sweep or a.photo_tour > 0:
        import logging
        logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
        for name in ("photo_tour", "wall_sweep"):
            logging.getLogger(name).setLevel(logging.INFO)
    if a.wall_sweep:
        from navigation.wall_sweep import explore_with_walls
        decisions = explore_with_walls(nav, tracker, load_policy(spec), ocfg, a.mission)
    else:
        decisions = run_mission(nav, tracker, load_policy(spec), max_time=a.mission, cfg=ocfg,
                                on_decision=video.on_decision if video else None)
    cands = verify(nav, det, evidence, out, cfg=vcfg, active=False)
    mission_s = nav.sim.time - ts0
    shots = None
    if a.photo_tour > 0:
        from navigation.photo_tour import photo_tour
        shots = photo_tour(nav, cands, out, det, mark=vcfg.mark, max_time=a.photo_tour)
    rows, false, rooms = score(gt, cands, evidence, bid)
    res_stop = {"min_camera_floor": a.min_camera[0], "min_camera_surfaces": a.min_camera[1],
                "stop_with_frontiers": not a.explore_all}
    known = grid.free() | grid.occupied()
    floor = free_floor_mask(bid, grid)
    res = {"scenario": scn["id"], "building": bid, "label": BUILDINGS[bid]["label"], "policy": Path(spec).name,
           "mission_min": round(mission_s / 60, 2), "wall_min": round((time.time() - t0) / 60, 2),
           "decisions": len(decisions), "path_m": nav.report()["path_length_m"],
           "collisions": len(nav.log.collisions),
           "floor_mapped_frac": round(float((known & floor).sum() / max(floor.sum(), 1)), 3),
           "camera_coverage": nav.coverage.coverage(),
           "marks": len(rows), "confirmed": sum(r["verdict"] == "confirmed" for r in rows),
           "probable": sum(r["verdict"] == "probable" for r in rows),
           "false_confirmed": len(false), "per_mark": rows, "false": false, "rooms": rooms,
           "verdicts": {v: sum(c.verdict == v for c in cands) for v in ("confirmed", "probable", "unconfirmed",
                                                                         "rejected")},
           "stop_rule": res_stop, "decision_log": decisions,
           "photo_tour": None if shots is None else {
               "taken": sum("photo" in x for x in shots), "found": sum(bool(x.get("found")) for x in shots),
               "pieces": len(shots), "tour_min": round((nav.sim.time - ts0 - mission_s) / 60, 2)}}
    finish(nav, det, pmap, evidence, windows, cands, out, f"{BUILDINGS[bid]['label']}: verified points of interest",
           extra={"building_result": {k: v for k, v in res.items() if k != "decision_log"}}, crime_path=False)
    pois = [{"xyz": np.asarray(c.xyz, float).tolist(), "verdict": c.verdict, "id": c.id} for c in cands]
    truth = [{"xyz": m["center"], "id": m["id"]} for m in gt.get("marks", [])]
    res["lidar_map"] = lmap.save(out, pois=pois, path_xy=np.array(lhook.path), truth=truth,
                                 title=f"{BUILDINGS[bid]['label']}: 3-D LiDAR map, points of interest "
                                       f"({res['confirmed']}/{res['marks']} vinyl confirmed, "
                                       f"{res['mission_min']} min)")
    json.dump(res, open(out / "result.json", "w"), indent=1, default=float)
    if video:
        import cv2
        for k, img in video.stills.items():
            cv2.imwrite(str(out / f"video_still_{k}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 88])
        video.end_card([out / "map.png", out / "lidar_map_3d.png"])
        res["video"] = str(video.close())
    sim.close()
    print(f"[{scn['id']}] {res['confirmed']}+{res['probable']}/{res['marks']} vinyl, {len(false)} false, "
          f"{res['mission_min']} min, mapped {res['floor_mapped_frac']:.0%}, collisions {res['collisions']}",
          flush=True)
    return res


def summary_md(results):
    L = ["# Crime-dog mission in the simulator buildings", "",
         f"Policy: `{results[0]['policy']}` (single decision loop), real-dog code path (10 cm guard, red-vinyl "
         "detector, object tracks). A vinyl piece counts as found when a confirmed / probable point of interest "
         f"is within {MATCH_M} m.", "",
         "| Building | Vinyl confirmed | + probable | False confirmed | Floor mapped | Mission | Path | Collisions |",
         "|---|---|---|---|---|---|---|---|"]
    for r in results:
        L.append(f"| {r['label']} | {r['confirmed']}/{r['marks']} | {r['probable']} | {r['false_confirmed']} | "
                 f"{r['floor_mapped_frac']:.0%} | {r['mission_min']} min | {r['path_m']:.0f} m | {r['collisions']} |")
    for r in results:
        L += ["", f"## {r['label']}", "", f"![3-D LiDAR map]({r['scenario']}/lidar_map_3d.png)", "",
              f"![2-D map]({r['scenario']}/map.png)", "", "| Room | Vinyl | Confirmed | Probable |", "|---|---|---|---|"]
        for room, d in r["rooms"].items():
            L.append(f"| {room} | {d['marks']} | {d['confirmed']} | {d['probable']} |")
        L += ["", "| Piece | Room | Surface | Photos | Verdict | Error |", "|---|---|---|---|---|---|"]
        for m in r["per_mark"]:
            L.append(f"| {m['mark']} | {m['room']} | {m['surface']} | {m['photos']} | {m['verdict']} | "
                     f"{'' if m['error_m'] is None else str(m['error_m']) + ' m'} |")
        if r["false"]:
            L += ["", "False confirmations: " + "; ".join(
                f"{f['candidate']} in the {f['room']} (nearest red object: {f['nearest_distractor']}, "
                f"{f['distractor_m']} m)" for f in r["false"])]
    return "\n".join(L) + "\n"


def _set_out(path):
    global OUT
    OUT = Path(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", type=int, nargs="*", default=sorted(SCENARIOS))
    ap.add_argument("--mission", type=float, default=600.0, help="mission time limit (sim s)")
    ap.add_argument("--policy", default=None, help="default weights/mission_policy.pt; or 'heuristic' / a .json")
    ap.add_argument("--min-camera", nargs=2, type=float, default=(0.7, 0.5), metavar=("FLOOR", "SURFACES"),
                    help="stop rule: stop only once the camera has seen this fraction of floor and surfaces")
    ap.add_argument("--explore-all", action="store_true",
                    help="do not stop while a reachable frontier is left (longer missions: 6-10 min)")
    ap.add_argument("--out", default=None, help="output folder (default outputs/buildings)")
    ap.add_argument("--video", type=int, nargs="*", default=None, metavar="SCENARIO",
                    help="also write mission.mp4 for these scenarios (e.g. --video 7); rendering only, same run")
    ap.add_argument("--wall-sweep", action="store_true",
                    help="when exploring ends, walk along the walls; explore any gap that opens (wall_sweep.py)")
    ap.add_argument("--photo-tour", type=float, default=0.0,
                    help="after scoring, photograph every piece found (photo_tour/), up to this many sim s; 0 = off")
    ap.add_argument("--jobs", type=int, default=1, help="buildings run in parallel (shared laptop: keep it small)")
    a = ap.parse_args()
    global OUT
    if a.out:
        OUT = Path(a.out).resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(max(1, min(a.jobs, len(a.scenario))), initializer=_set_out, initargs=(str(OUT),)) as p:
        results = p.map(run_one, [(n, a) for n in a.scenario])
    json.dump([{k: v for k, v in r.items() if k != "decision_log"} for r in results],
              open(OUT / "summary.json", "w"), indent=1, default=float)
    (OUT / "summary.md").write_text(summary_md(results))
    print((OUT / "summary.md").read_text())


if __name__ == "__main__":
    main()
