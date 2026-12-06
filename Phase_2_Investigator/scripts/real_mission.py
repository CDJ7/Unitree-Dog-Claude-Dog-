#!/usr/bin/env python3
"""Crime-dog mission on the REAL Go2 over Wi-Fi: map the room, collect points of interest, check them, reconstruct.

    python scripts/real_mission.py --ip 192.168.0.10                       # the whole room, then photos + review window
    python scripts/real_mission.py --ip 192.168.0.10 --phased              # the old three-phase run (~30 min)
    python scripts/real_mission.py --ip 192.168.0.10 --dry-run             # connect + sense only, never moves

Default: ONE decision loop (navigation/mission_policy.py): at every step the distilled policy picks a frontier, a
camera viewpoint, a close look at a promising stain track, or stop; stain photos are associated into tracks
(analysis/tracks.py) and a track seen up close and vinyl-like from several viewpoints is confirmed on the way past.
--phased runs the old pipeline below.
Phases (same pipeline as scripts/crime_mission.py in the sim, with real/go2_session.py in place of the simulator):
  1. explore  - frontier exploration with the LiDAR (navigation/), paths planned around obstacles, until no
                reachable unknown space is left (or --explore seconds);
  2. patrol   - camera patrol: viewpoints until the camera has looked at every reachable floor / wall surface;
     throughout 1-2: stains (red vinyl) + YOLO-World objects every --every s (perception/); every stain sighting
     is saved with its photo; windows / glass doors are told from walls by the camera (navigation/windows.py) and
     floor-length glass the LiDAR sees through becomes a virtual wall;
  3. verify   - every stain candidate is scored by how often it was photographed vs how often it was in view,
                then revisited and photographed again (analysis/verify.py): confirmed / probable / rejected;
  4. reconstruct the crime path from the verified stains only (analysis/). Every motion command passes the 10 cm LiDAR proximity guard; the dog's
built-in obstacle avoidance is switched off while it runs and back on at the end.

SAFETY: UNTESTED on the dog. Someone stands by the dog the whole time. SPACE (anywhere, captured globally)
stops the dog and ends the mission; ESC does the same. The map is limited to --extent metres around the start
so the dog cannot leave the room through an open door. Run it from your own terminal, not through Claude
(the keyboard is captured globally).
Outputs: outputs/real_mission/<time>/: map.png, report.html (every candidate with its photos and verdict),
verification.json, pois.json (verified), pois_all.json (raw), reconstruction.json, evidence/<candidate>/,
photo_tour/ (one photo per piece found, taken after the mission; sheet.jpg), map_grid.npz,
sightings/, frames/, progress.json (checkpointed every 30 s during the run).
"""
import argparse
import json
import logging
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.append(str(REPO / "go2_stream"))   # last: its `perception` must not shadow ours

log = logging.getLogger("real_mission")


class Abort(Exception):
    pass


def start_estop():
    """SPACE / ESC anywhere -> abort. Returns the event."""
    ev = threading.Event()
    try:
        from pynput import keyboard

        def on_press(k):
            if k in (keyboard.Key.space, keyboard.Key.esc):
                ev.set()
        keyboard.Listener(on_press=on_press, daemon=True).start()
    except Exception as e:                      # noqa: BLE001
        raise SystemExit(f"Emergency-stop keyboard listener unavailable ({e}): not starting.")
    return ev


def review_window(nav, det, vcfg, cands, out, home_xy, home_yaw):
    """The review window with the dog still connected: photos, yes / no labels, "Go to it" walks the dog to a
    piece (planned like the photo tour), faces it and takes a new photo; "Back to start" walks it home."""
    from analysis.review_gui import ReviewGUI
    from navigation.photo_tour import _look, draw, plan_spot
    import cv2
    by_id = {c.id: c for c in cands}
    shots = {"n": 0}

    def goto(cid, info):
        c = by_id.get(cid)
        if c is None:
            raise RuntimeError(f"{cid} is not a candidate of this run")
        plan = plan_spot(nav, c)
        if plan is None:
            raise RuntimeError("no reachable spot with a clear view of it")
        spot, path_m, _ = plan
        xyz = np.asarray(c.xyz, float)
        if not nav.go_to(spot, timeout=30.0 + 10.0 * path_m, tol=0.3, final_tol=0.2, stuck_s=6.0) and \
                float(np.linalg.norm(nav.sim.state().position[:2] - spot)) > 0.5:
            raise RuntimeError("could not reach the photo spot")
        nav.turn_to(xyz[:2], timeout=8.0)
        f, b, off = _look(nav, det, xyz, vcfg.mark, 1.0)
        if f is None:
            return None
        shots["n"] += 1
        d = float(np.linalg.norm(nav.sim.state().position[:2] - xyz[:2]))
        if b is not None:
            img, _ = draw(f, f"{cid} (asked for)  found, {d:.1f} m away", blob=b)
        else:
            uv, z = f.project(xyz)
            img, _ = draw(f, f"{cid} (asked for)  NOT FOUND in this photo", uv=uv[0] if z[0] > 0 else None,
                          found=False)
        p = out / "photo_tour" / f"{cid}_goto{shots['n']}.jpg"
        p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        log.info("Review: walked to %s; photo %s (%s)", cid, p.name, "found" if b is not None else "not found")
        return p

    def home():
        nav.go_to(home_xy, timeout=180.0, tol=1.0, final_tol=0.2, stuck_s=8.0)
        nav.turn_to(home_xy + np.array([np.cos(home_yaw), np.sin(home_yaw)]), timeout=10.0)

    log.info("Review window open: label each piece; 'Go to it' walks the dog there (Stop dog / SPACE stops)")
    def halt():
        nav.vel.stop()                           # cancel the last walking command, however the move ended

    def live_map():
        st = nav.sim.state()
        path = np.array([(x, y) for _, x, y, _ in nav.log.path]) if len(nav.log.path) else None
        return {"free": nav.grid.free(), "occupied": nav.grid.occupied(), "origin": nav.grid.origin,
                "res": nav.grid.res, "path": path, "dog": (st.position[0], st.position[1], st.yaw)}

    gui = ReviewGUI(out, goto=goto, home=home, halt=halt, map_source=live_map)
    nav.on_tick.append(gui.tick)
    try:
        labels = gui.run()
    finally:
        nav.on_tick.remove(gui.tick)
        nav.tick(0, 0, 0)
    log.info("Review done: vinyl %s; not vinyl %s (labels.json)", [k for k, v in labels.items() if v.get("vinyl")],
             [k for k, v in labels.items() if v.get("vinyl") is False])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ip", required=True, help="the dog's IP on the router")
    ap.add_argument("--extent", nargs=2, type=float, default=(12.0, 12.0), metavar=("W", "H"),
                    help="map size in metres, centred on the start (default 12 x 12 m: the section the pieces are in; "
                         "frontiers outside are never visited, so a smaller one keeps the dog in)"
                         " ("
                         "outside are never visited, so it also keeps the dog in)")
    ap.add_argument("--policy", default=None,
                    help="decision policy: a distilled policy (.pt, default weights/mission_policy.pt if present) or "
                         "'heuristic' (navigation/mission_policy.py)")
    ap.add_argument("--mission", type=float, default=900.0, help="max seconds for the whole mission (single loop)")
    ap.add_argument("--min-camera", nargs=2, type=float, default=None, metavar=("FLOOR", "SURFACES"),
                    help="stop only once the camera has seen this fraction of floor and walls (default: real_go2.yaml "
                         "mission section; 0 0 = let the policy stop whenever it likes)")
    ap.add_argument("--phased", action="store_true",
                    help="the old mission instead: explore, then camera patrol, then revisit every candidate")
    ap.add_argument("--explore", type=float, default=900.0, help="--phased: max seconds of frontier exploration")
    ap.add_argument("--patrol", type=float, default=600.0, help="--phased: max seconds of camera patrol")
    ap.add_argument("--verify", type=float, default=420.0,
                    help="max seconds revisiting stain candidates (0 = score them from the run's photos only)")
    ap.add_argument("--every", type=float, default=0.5, help="detect POIs every this many seconds")
    ap.add_argument("--no-objects", action="store_true", help="stains only (also disables window detection)")
    ap.add_argument("--driver", default="pursuit",
                    help="pursuit (default on the dog until the learned driver has been tried there) or "
                         "td7:weights/td7_driver.pt")
    ap.add_argument("--explore-all", action="store_true", default=True,
                    help="(default) do not stop while a reachable frontier is left: map the whole room")
    ap.add_argument("--may-stop-early", dest="explore_all", action="store_false",
                    help="let the policy stop while frontiers are left")
    ap.add_argument("--explore-first", action="store_true", default=False,
                    help="frontiers only until the map is done, then checks (ExploreFirstPolicy). Off by default: "
                         "the policy alone mixes close checks of promising pieces into exploring, as in real runs 1-2 "
                         "(2026-12-05: run 2 had no false confirmations and no stuck events; runs 9-10 with explore "
                         "first confirmed pieces from passing glances and 2 of run 9's 4 confirmations were not vinyl)")
    ap.add_argument("--no-explore-first", dest="explore_first", action="store_false", help=argparse.SUPPRESS)
    ap.add_argument("--no-tour-verdicts", dest="tour_verdicts", action="store_false",
                    help="do not let the photo tour's close photos change the verdicts")
    ap.add_argument("--no-camera-check", dest="camera_check", action="store_false",
                    help="do not let the camera's view of open floor overrule LiDAR walls in the map "
                         "(mapping/camera_freespace.py)")
    ap.add_argument("--no-record", dest="record", action="store_false",
                    help="do not record the dog's camera (default: <run>/camera.mp4, real time, 10 fps)")
    ap.add_argument("--no-gui", dest="gui", action="store_false",
                    help="no review window at the end (photos, yes / no labels, go to a piece)")
    ap.add_argument("--no-return", dest="return_home", action="store_false",
                    help="do not walk back to the start spot at the end")
    ap.add_argument("--wall-sweep", action="store_true",
                    help="when exploring ends, also walk along the walls (navigation/wall_sweep.py; slower)")
    ap.add_argument("--photo-tour", type=float, default=300.0,
                    help="after the mission, go back and photograph every piece found, for up to this many s "
                         "(photo_tour/ in the output folder); 0 = off")
    ap.add_argument("--dry-run", action="store_true", help="connect, stand-check and sense for 20 s; never move")
    ap.add_argument("--config", default=str(ROOT / "real/real_go2.yaml"))
    a = ap.parse_args()
    import signal

    def _stop(signum, _frame):                  # kill / a background job's SIGINT: stop like SPACE (outputs kept)
        raise KeyboardInterrupt(f"signal {signum}")
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)         # background jobs inherit SIGINT as ignored: take it back
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    for n in ("real_mission", "main_wifi", "real_go2", "poi_detector", "gpu", "investigation", "photo_tour", "camera_recorder",
              "wall_sweep"):
        logging.getLogger(n).setLevel(logging.INFO)

    cfg = yaml.safe_load(open(a.config))
    guard_cfg = yaml.safe_load(open(REPO / "go2_stream/config.yaml"))["proximity_guard"]
    import sim_env  # noqa: F401  (interfaces only; no simulator is opened)
    # Phase 2 modules first: main_wifi puts go2_stream (which has its own `perception`) at the front of sys.path
    from analysis.poi_map import POIMap
    from analysis.verify import EvidenceLog, VerifyConfig, verify
    from navigation.explorer import Navigator
    from navigation.occupancy import OccupancyGrid
    from navigation.windows import WindowMap
    from perception.poi_detector import POIDetector, POIDetectorConfig
    from real.go2_session import LinkLost, RealGo2Session
    from real.investigation import EvidenceHook, detector_kw, finish
    from main_wifi import WifiLidar, builtin_avoidance
    from real_go2.sources import WebRTCLink

    out = ROOT / "outputs/real_mission" / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    estop = start_estop()
    log.info("Connecting to %s ...", a.ip)
    link = WebRTCLink(ip=a.ip)
    wl = WifiLidar(link)
    sess = RealGo2Session(link, wl, cfg, guard_cfg)
    restore_avoid = False
    nav = det = hook = windows = cands = None
    pmap = POIMap()
    vcfg = VerifyConfig(**cfg.get("verify", {}))
    evidence = EvidenceLog(out, mark=vcfg.mark)
    from analysis.tracks import Tracker
    tracker = evidence.tracker = Tracker()       # object-level association of every stain photo
    decisions = []
    phase = "start"
    t_start = time.monotonic()
    camrec = None
    if a.record:
        from real.camera_recorder import CameraRecorder
        camrec = CameraRecorder(link, out / "camera.mp4", label=lambda: phase)   # reads `phase` as it changes
        camrec.start()
        import atexit
        atexit.register(camrec.stop)            # a playable file even if the script ends on an error
        log.info("Recording the dog's camera to %s", out / "camera.mp4")
    try:
        t0 = time.monotonic()
        while wl.body_points(cfg["lidar"]["max_age_s"]) is None:          # map only arrives while standing
            if time.monotonic() - t0 > 15:
                raise SystemExit("No LiDAR map after 15 s: stand the dog up first (main_wifi.py, R), then retry.")
            time.sleep(0.2)
        pts, _, _ = wl.body_points(1.0)
        log.info("LiDAR map: %d points. Pose: %s", len(pts), np.round(wl._pose, 2).tolist())
        det = POIDetector(POIDetectorConfig(use_objects=not a.no_objects, **detector_kw(cfg)))
        if a.dry_run:
            for i in range(40):
                f = sess.camera()
                stains, objs = det.detect_frame(f)
                det.add_to_map(pmap, stains, objs)
                sc = sess.lidar()
                fwd = sc.ranges[len(sc.ranges) // 2]
                print(f"[dry-run {i * 0.5:4.1f}s] forward range {fwd:.2f} m, stains {len(stains)}, "
                      f"objects {[o.label for o in objs]}", flush=True)
                time.sleep(0.5)
            pmap.save(out / "pois.json")
            print(f"dry run done (no motion). wrote {out}")
            return 0
        was_on = builtin_avoidance(link)
        if was_on and builtin_avoidance(link, False):
            restore_avoid = True
            log.info("Built-in obstacle avoidance OFF for the mission (10 cm guard active)")
        st = sess.state()
        W, H = a.extent
        grid = OccupancyGrid(origin=st.position[:2] - np.array([W / 2, H / 2]), size=(W, H))
        windows = WindowMap(grid)
        hook = EvidenceHook(det, pmap, evidence, windows, a.every, out, vcfg=vcfg)
        from mapping.camera_freespace import CameraFreeSpace
        cfs = CameraFreeSpace() if a.camera_check else None
        cfs_last = [None]

        def camera_check(nav_):                  # each new evidence frame also checks the LiDAR map
            f = getattr(hook, "last_frame", None)
            if cfs is None or f is None or f is cfs_last[0]:
                return
            cfs_last[0] = f
            try:
                cfs.update(nav_.grid, f)
            except Exception as e:               # noqa: BLE001  never end a run over the map check
                log.warning("camera map check failed on one frame (%s)", e)

        def check_estop(_nav):
            if estop.is_set():
                raise Abort()
        # one rule for how close the dog may get: the guard's gap (10 cm from the body). The navigator's own safety
        # layer and its tight-passage planning radius use the same footprint and gap instead of their sim defaults.
        from navigation.local import SafetyConfig, SafetyLayer
        g = guard_cfg
        safety = SafetyLayer(SafetyConfig(half_length=max(g["body_front_m"], g["body_rear_m"]),
                                          half_width=g["body_half_width_m"], corridor_margin=0.0,
                                          stop_dist=g["gap_m"] + 0.02, slow_dist=g["gap_m"] + 0.35))
        from navigation.velocity import SpeedLimits
        lim = cfg["limits"]
        nav = Navigator(sess, grid=grid, on_tick=[check_estop, hook, camera_check], safety=safety,
                        tight_radius=g["body_half_width_m"] + g["gap_m"] + 0.01, holonomic=True,
                        limits=SpeedLimits(vx=lim["vx"], vy=lim["vy"], wz=lim["wz"]))
        st0 = sess.state()
        home_xy, home_yaw = np.array(st0.position[:2], float), float(st0.yaw)   # walked back to at the end
        cov = cfg.get("coverage", {})
        if cov:                                  # the real camera's FOV, and how near the vinyl must be to be seen
            from navigation.coverage import CameraCoverage
            nav.coverage = CameraCoverage(grid, hfov_deg=cfg["camera"]["hfov_deg"],
                                          max_range=cov.get("max_range", 3.0),
                                          floor_range=tuple(cov.get("floor_range", (0.7, 2.5))))
        if a.driver.startswith("td7:"):
            from navigation.rl.driver import LearnedDriver
            nav.driver = LearnedDriver(a.driver[4:], det.device or "cpu",
                                       lambda: np.array([(*p.xy, 0.15) for p in pmap.stains("floor") if p.n_obs >= 3]
                                                        ).reshape(-1, 3))
        if a.phased:
            phase = "explore"
            log.info("Exploring (SPACE = stop)")
            nav.explore(max_time=a.explore)
            if a.patrol > 0:
                phase = "patrol"
                log.info("Room mapped. Camera patrol (SPACE = stop)")
                nav.patrol(max_time=a.patrol, max_viewpoints=cfg.get("coverage", {}).get("max_viewpoints", 25))
            phase = "verify"
            log.info("Checking every stain candidate (SPACE = stop)")
            cands = verify(nav, det, evidence, out, cfg=vcfg, max_time=a.verify, active=a.verify > 0)
        else:
            from navigation.mission_policy import load_policy, run_mission
            spec = a.policy or (str(ROOT / "weights/mission_policy.pt")
                                if (ROOT / "weights/mission_policy.pt").exists() else "heuristic")
            policy = load_policy(spec)
            if a.explore_first:
                from navigation.mission_policy import ExploreFirstPolicy
                policy = ExploreFirstPolicy(policy)
                log.info("Explore first: frontiers until the whole room is mapped, then the policy's views / checks")
            if cfs is not None:
                log.info("Camera check on: open floor seen by the camera overrules LiDAR walls in the map")
            phase = "mission"
            log.info("Mission (one decision loop, policy %s, up to %.0f s; SPACE = stop)", Path(spec).name, a.mission)
            from navigation.mission_policy import OptionConfig
            mc = a.min_camera or (cfg.get("mission", {}).get("min_camera_floor", 0.0),
                                  cfg.get("mission", {}).get("min_camera_surfaces", 0.0))
            log.info("Stop rule: camera must have seen %.0f%% of the floor and %.0f%% of the walls", 100 * mc[0],
                     100 * mc[1])
            if a.explore_all:
                log.info("Explore-all: no stopping while a reachable frontier is left")
            from navigation.wall_sweep import explore_with_walls
            if a.wall_sweep:
                log.info("Wall sweep on: when exploring ends, walk along the walls (gaps, wall pieces)")
            decisions = explore_with_walls(nav, tracker, policy,
                                           OptionConfig(min_camera_floor=mc[0], min_camera_surfaces=mc[1],
                                                        stop_with_frontiers=not a.explore_all),
                                           a.mission, sweep=a.wall_sweep)
            cands = verify(nav, det, evidence, out, cfg=vcfg, active=False)
            if a.photo_tour > 0:
                from navigation.photo_tour import photo_tour
                phase = "photo tour"
                log.info("Photo tour: one photo of every piece found (up to %.0f s; SPACE = stop)", a.photo_tour)
                shots = photo_tour(nav, cands, out, det, mark=vcfg.mark, max_time=a.photo_tour)
                if a.tour_verdicts:
                    from navigation.photo_tour import tour_verdicts
                    from analysis.verify import write_outputs
                    changed = tour_verdicts(cands, shots)
                    write_outputs(cands, evidence, out)
                    log.info("Close photos changed %d verdicts: %s", len(changed), ", ".join(changed) or "none")
        if a.gui and cands is not None:
            phase = "review"
            review_window(nav, det, vcfg, cands, out, home_xy, home_yaw)
        if a.return_home:
            phase = "return"
            log.info("Walking back to the start spot (%.2f, %.2f) (SPACE = stop)", *home_xy)
            # tol 1.0: the nearest reachable point if the start itself is no longer (someone stood beside the dog)
            back = nav.go_to(home_xy, timeout=180.0, tol=1.0, final_tol=0.2, stuck_s=8.0)
            nav.turn_to(home_xy + np.array([np.cos(home_yaw), np.sin(home_yaw)]), timeout=10.0)
            left = float(np.linalg.norm(sess.state().position[:2] - home_xy))
            (log.info if back else log.warning)("Back at the start: %.2f m from it", left)
        phase = "done"
    except Abort:
        log.warning("EMERGENCY STOP during %s: mission aborted by SPACE/ESC", phase)
    except KeyboardInterrupt:
        log.warning("Interrupted during %s", phase)
    except LinkLost as e:
        log.error("Mission ended during %s: %s", phase, e)
    except Exception:                               # noqa: BLE001  keep what was collected
        log.exception("Mission failed during %s; saving what was collected", phase)
    finally:
        try:
            sess.stop()
        finally:
            if restore_avoid:
                ok = builtin_avoidance(link, True)
                (log.info if ok else log.error)("Built-in obstacle avoidance %s", "back ON" if ok else
                                                "could NOT be switched back on: turn it on in the Unitree app")
    if nav is not None:
        if cands is None:                           # stopped early: score the candidates from the photos only
            cands = verify(nav, det, evidence, out, cfg=vcfg, active=False)
        rec = finish(nav, det, pmap, evidence, windows, cands, out,
                     "Real Go2: verified points of interest and reconstructed crime path",
                     extra={"ended_in_phase": phase, "minutes": round((time.monotonic() - t_start) / 60, 1),
                            "camera": hook.stats() if hook else None, "decisions": decisions})
        print()
        for c in cands:
            print(f"  {c.id:4s} {c.verdict:11s} at ({c.xyz[0]:5.2f}, {c.xyz[1]:5.2f}) m  {c.frames:3d} photos / "
                  f"{c.in_view:3d} in view  {c.reason}")
        for s in windows.segments():
            print(f"  {s['kind']}: {s['start']} -> {s['end']} ({s['length_m']} m)")
        print("\n".join(rec.summary()))
        print(f"wrote {out}\n  map:    {out / 'map.png'}\n  report: {out / 'report.html'}")
    if camrec is not None:
        camrec.stop()
    link.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
