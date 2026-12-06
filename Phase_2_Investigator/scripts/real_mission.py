#!/usr/bin/env python3
"""Crime-dog mission on the REAL Go2 over Wi-Fi: map the room, collect points of interest, check them, reconstruct.

    python scripts/real_mission.py --ip 192.168.0.10 --extent 8 8          # a full run (up to 7 min)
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ip", required=True, help="the dog's IP on the router")
    ap.add_argument("--extent", nargs=2, type=float, default=(8.0, 8.0), metavar=("W", "H"),
                    help="map size in metres, centred on the start: make it bigger than the room (frontiers "
                         "outside are never visited, so it also keeps the dog in)")
    ap.add_argument("--policy", default=None,
                    help="decision policy: a distilled policy (.pt, default weights/mission_policy.pt if present) or "
                         "'heuristic' (navigation/mission_policy.py)")
    ap.add_argument("--mission", type=float, default=420.0, help="max seconds for the whole mission (single loop)")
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
    ap.add_argument("--explore-all", action="store_true",
                    help="do not stop while a reachable frontier is left (map the whole room; longer missions)")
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
    for n in ("real_mission", "main_wifi", "real_go2", "poi_detector", "gpu", "investigation", "photo_tour"):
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
        nav = Navigator(sess, grid=grid, on_tick=[check_estop, hook], safety=safety,
                        tight_radius=g["body_half_width_m"] + g["gap_m"] + 0.01, holonomic=True,
                        limits=SpeedLimits(vx=lim["vx"], vy=lim["vy"], wz=lim["wz"]))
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
            phase = "mission"
            log.info("Mission (one decision loop, policy %s, up to %.0f s; SPACE = stop)", Path(spec).name, a.mission)
            from navigation.mission_policy import OptionConfig
            mc = a.min_camera or (cfg.get("mission", {}).get("min_camera_floor", 0.0),
                                  cfg.get("mission", {}).get("min_camera_surfaces", 0.0))
            log.info("Stop rule: camera must have seen %.0f%% of the floor and %.0f%% of the walls", 100 * mc[0],
                     100 * mc[1])
            if a.explore_all:
                log.info("Explore-all: no stopping while a reachable frontier is left")
            decisions = run_mission(nav, tracker, policy, max_time=a.mission,
                                    cfg=OptionConfig(min_camera_floor=mc[0], min_camera_surfaces=mc[1],
                                                     stop_with_frontiers=not a.explore_all))
            cands = verify(nav, det, evidence, out, cfg=vcfg, active=False)
            if a.photo_tour > 0:
                from navigation.photo_tour import photo_tour
                phase = "photo tour"
                log.info("Photo tour: one photo of every piece found (up to %.0f s; SPACE = stop)", a.photo_tour)
                photo_tour(nav, cands, out, max_time=a.photo_tour)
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
    link.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
