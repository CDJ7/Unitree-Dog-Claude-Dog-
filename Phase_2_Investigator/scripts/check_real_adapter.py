#!/usr/bin/env python3
"""Run the REAL-dog code path (real/go2_session.py) against the simulator, before trying it on the dog.

    python scripts/check_real_adapter.py --scenario 5 --explore 120

A fake Wi-Fi link stands in for the Go2: its camera frames, pose, LiDAR "voxel map" and sport commands come
from / go to the MuJoCo scene. So the real session's planar scan from voxel points, floor-plane + LiDAR depth,
10 cm guard, the explorer, POI detection and the reconstruction all run exactly as on the dog. Differences
that remain: the sim's LiDAR points are not 5 cm voxels, and its camera mount is the sim's, not real_go2.yaml's
(the check uses the sim camera pose so placement is comparable). Outputs: outputs/real_adapter_check/<id>/.
"""
import argparse
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))

import sim_env  # noqa: E402,F401

from analysis.crime_path import reconstruct  # noqa: E402
from analysis.poi_map import POIMap, dist_xy  # noqa: E402
from navigation.explorer import Navigator  # noqa: E402
from perception.poi_detector import POIDetector  # noqa: E402
from scripts.crime_mission import POIHook, draw  # noqa: E402
from sim_env.launch import add_sim_args, session_from_args  # noqa: E402

# The real session loads go2_stream/proximity_guard.py by file path (go2_stream's `sim` package must never be on
# sys.path: it would shadow the simulator's namespace package `sim`).
RealGo2Session = odom_to_body = None


def _late_imports():
    global RealGo2Session, odom_to_body
    from real.go2_session import RealGo2Session as _rs, load_proximity_guard
    RealGo2Session, odom_to_body = _rs, load_proximity_guard().odom_to_body


class SimSport:
    def __init__(self, sim):
        self.sim, self.calls = sim, 0

    def Move(self, vx, vy, wz):
        self.sim.cmd_vel(vx, vy, wz)
        self.calls += 1

    def StopMove(self):
        self.sim.stop()


class SimLink:
    def __init__(self, sim):
        self.sim, self.sport_client = sim, SimSport(sim)

    def frame(self):
        import cv2
        return cv2.resize(self.sim.camera().rgb[..., ::-1], (1280, 720)), 1


class SimWifiLidar:
    """What main_wifi.WifiLidar provides, from the simulator: odometry pose (z = body height) + LiDAR points."""

    def __init__(self, sim, body_h):
        self.sim, self.body_h, self._lock = sim, body_h, threading.Lock()

    @property
    def _pose(self):
        st = self.sim.state()
        return (float(st.position[0]), float(st.position[1]), self.body_h, float(st.yaw))

    @property
    def _pose_t(self):
        return self.sim.time

    def body_points(self, max_age_s):
        pw = self.sim.lidar().points_world()
        x, y, z, yaw = self._pose
        return odom_to_body(pw, (x, y, z), yaw), 1, self.sim.time


def sim_driven_session(*args):
    """The real session, but time advances with the simulator instead of the wall clock."""
    class SimDrivenSession(RealGo2Session):
        @property
        def time(self):
            return self.link.sim.time

        def step(self, dt):
            self.link.sim.step(dt)

        def camera_pose(self):                   # compare like with like: the sim camera's real mount
            return self.link.sim.camera_pose()
    return SimDrivenSession(*args)


def main():
    ap = add_sim_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--explore", type=float, default=120.0)
    ap.add_argument("--patrol", type=float, default=0.0)
    ap.add_argument("--verify", type=float, default=-1,
                    help="also run the real mission's evidence log + window map + stain verification, revisiting "
                         "candidates for up to this many sim seconds (0 = photos only; default: off)")
    ap.add_argument("--loop", action="store_true",
                    help="with --verify 0: the single decision loop (navigation/mission_policy.py) for up to --explore s")
    ap.add_argument("--policy", default="heuristic", help="with --loop: 'heuristic' or a distilled policy .pt")
    a = ap.parse_args()
    sim, gt = session_from_args(a)
    _late_imports()
    cfg = yaml.safe_load(open(ROOT / "real/real_go2.yaml"))
    guard = yaml.safe_load(open(REPO / "go2_stream/config.yaml"))["proximity_guard"]
    body_h = float(sim.state().position[2])
    cfg["world"]["body_height_m"] = body_h
    sess = sim_driven_session(SimLink(sim), SimWifiLidar(sim, body_h), cfg, guard)
    pmap = POIMap()
    det = POIDetector()
    if a.verify >= 0:
        return run_verified(a, sim, gt, sess, det, pmap)
    nav = Navigator(sess, on_tick=[POIHook(det, pmap, 0.5)])
    t0 = time.time()
    nav.explore(max_time=a.explore)
    if a.patrol > 0:
        nav.patrol(max_time=a.patrol)
    rr, cc = np.nonzero(nav.grid.occupied())
    rec = reconstruct(pmap, walls_xy=nav.grid.to_xy(rr, cc))
    out = ROOT / "outputs/real_adapter_check" / (gt["scenario_id"] if gt else "env")
    out.mkdir(parents=True, exist_ok=True)
    rep = nav.report()
    res = {"wall_time_s": round(time.time() - t0, 1), "moves_sent": sess.link.sport_client.calls,
           "navigation": {k: v for k, v in rep.items() if k not in ("goals", "collisions")},
           "n_stain_pois": len(pmap.stains()), "reconstruction": rec.to_dict()}
    v = [m for m in (gt or {}).get("mannequins", []) if m.get("role") == "victim"]
    if v and rec.attack:
        res["errors_m"] = {"attack": round(dist_xy(rec.attack.xy, v[0].get("event_position") or v[0]["position"]), 2),
                           "best_final": round(min(dist_xy(h.xy, v[0]["position"]) for h in rec.finals), 2)}
    json.dump(res, open(out / "result.json", "w"), indent=1, default=float)
    draw(nav, gt, pmap, rec, out / "map.png", "Real-dog code path on the simulator")
    print(json.dumps({k: res[k] for k in ("moves_sent", "n_stain_pois")}),
          {k: rep[k] for k in ("path_length_m", "camera_coverage", "n_collisions")}, res.get("errors_m"))


def run_verified(a, sim, gt, sess, det, pmap):
    """The real mission's phases (real/investigation.py) on the simulator, scored against the ground truth."""
    from analysis.verify import EvidenceLog, verify
    from navigation.windows import WindowMap
    from real.investigation import EvidenceHook, finish
    out = ROOT / "outputs/real_adapter_check" / ((gt["scenario_id"] if gt else "env") + "_verified")
    if out.exists():
        import shutil
        shutil.rmtree(out)
    out.mkdir(parents=True)
    evidence = EvidenceLog(out)
    from analysis.tracks import Tracker
    tracker = evidence.tracker = Tracker()
    nav = Navigator(sess, holonomic=a.loop)
    windows = WindowMap(nav.grid)
    hook = EvidenceHook(det, pmap, evidence, windows, 0.5, out)
    nav.on_tick.append(hook)
    t0, ts0 = time.time(), nav.sim.time
    decisions = []
    if a.loop:                               # the single decision loop (navigation/mission_policy.py)
        from navigation.mission_policy import load_policy, run_mission
        decisions = run_mission(nav, tracker, load_policy(a.policy), max_time=a.explore)
        cands = verify(nav, det, evidence, out, active=False)
    else:
        nav.explore(max_time=a.explore)
        if a.patrol > 0:
            nav.patrol(max_time=a.patrol)
        cands = verify(nav, det, evidence, out, max_time=a.verify, active=a.verify > 0)
    res = {"wall_time_s": round(time.time() - t0, 1), "mission_s": round(nav.sim.time - ts0, 1),
           "camera": hook.stats(), "decisions": decisions}
    if gt:                                   # how many candidates sit on a real stain cluster?
        cl = [np.asarray(c["center"], float) for c in gt.get("clusters", [])]
        res["candidates_vs_truth"] = [
            {"id": c.id, "verdict": c.verdict, "frames": c.frames, "in_view": c.in_view,
             "nearest_true_cluster_m": round(min((dist_xy(c.xyz, q) for q in cl), default=float("inf")), 2)}
            for c in cands]
    rec = finish(nav, det, pmap, evidence, windows, cands, out, "Real-dog pipeline (verified) on the simulator",
                 extra=res)
    print(json.dumps({"verdicts": {v: sum(c.verdict == v for c in cands) for v in
                                   ("confirmed", "probable", "unconfirmed", "rejected")},
                      "camera": hook.stats(), "wall_time_s": res["wall_time_s"], "mission_s": res["mission_s"],
                      "collisions": len(nav.log.collisions)}))
    for r in res.get("candidates_vs_truth", []):
        print(r)
    print(rec.summary()[0] if rec.attack else "no reconstruction", "|", out)


if __name__ == "__main__":
    main()
