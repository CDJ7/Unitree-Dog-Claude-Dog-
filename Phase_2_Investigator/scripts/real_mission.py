#!/usr/bin/env python3
"""Crime-dog mission on the REAL Go2 over Wi-Fi: map the room, collect points of interest, reconstruct.

    python scripts/real_mission.py --ip 192.168.0.10 --extent 6 5 --explore 240 --patrol 180
    python scripts/real_mission.py --ip 192.168.0.10 --dry-run          # connect + sense only, never moves

Same pipeline as scripts/crime_mission.py (sim), with real/go2_session.py in place of the simulator:
frontier exploration + camera patrol (navigation/), stain regions + YOLO-World objects (perception/),
crime-path reconstruction (analysis/). Every motion command passes the 10 cm LiDAR proximity guard; the dog's
built-in obstacle avoidance is switched off while it runs and back on at the end.

SAFETY: UNTESTED on the dog. Someone stands by the dog the whole time. SPACE (anywhere, captured globally)
stops the dog and ends the mission; ESC does the same. The map is limited to --extent metres around the start
so the dog cannot leave the room through an open door. Run it from your own terminal, not through Claude
(the keyboard is captured globally).
Outputs: outputs/real_mission/<time>/ (pois.json, reconstruction.json, map.png).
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
    ap.add_argument("--extent", nargs=2, type=float, default=(6.0, 5.0), metavar=("W", "H"),
                    help="map size in metres, centred on the start (frontiers outside are never visited)")
    ap.add_argument("--explore", type=float, default=240.0, help="max seconds of frontier exploration")
    ap.add_argument("--patrol", type=float, default=180.0, help="max seconds of camera patrol")
    ap.add_argument("--every", type=float, default=0.5, help="detect POIs every this many seconds")
    ap.add_argument("--no-objects", action="store_true")
    ap.add_argument("--driver", default="pursuit",
                    help="pursuit (default on the dog until the learned driver has been tried there) or "
                         "td7:weights/td7_driver.pt")
    ap.add_argument("--dry-run", action="store_true", help="connect, stand-check and sense for 20 s; never move")
    ap.add_argument("--config", default=str(ROOT / "real/real_go2.yaml"))
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    for n in ("real_mission", "main_wifi", "real_go2", "poi_detector", "gpu"):
        logging.getLogger(n).setLevel(logging.INFO)

    cfg = yaml.safe_load(open(a.config))
    guard_cfg = yaml.safe_load(open(REPO / "go2_stream/config.yaml"))["proximity_guard"]
    import sim_env  # noqa: F401  (interfaces only; no simulator is opened)
    # Phase 2 modules first: main_wifi puts go2_stream (which has its own `perception`) at the front of sys.path
    from analysis.crime_path import reconstruct
    from analysis.poi_map import POIMap
    from navigation.explorer import Navigator
    from navigation.occupancy import OccupancyGrid
    from perception.poi_detector import POIDetector, POIDetectorConfig
    from real.go2_session import RealGo2Session
    from scripts.crime_mission import POIHook, draw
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
    nav = None
    pmap = POIMap()
    try:
        t0 = time.monotonic()
        while wl.body_points(cfg["lidar"]["max_age_s"]) is None:          # map only arrives while standing
            if time.monotonic() - t0 > 15:
                raise SystemExit("No LiDAR map after 15 s: stand the dog up first (main_wifi.py, R), then retry.")
            time.sleep(0.2)
        pts, _, _ = wl.body_points(1.0)
        log.info("LiDAR map: %d points. Pose: %s", len(pts), np.round(wl._pose, 2).tolist())
        det = POIDetector(POIDetectorConfig(use_objects=not a.no_objects))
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
        hook = POIHook(det, pmap, a.every)

        def check_estop(_nav):
            if estop.is_set():
                raise Abort()
        nav = Navigator(sess, grid=grid, on_tick=[check_estop, hook])
        if a.driver.startswith("td7:"):
            from navigation.rl.driver import LearnedDriver
            nav.driver = LearnedDriver(a.driver[4:], det.device or "cpu",
                                       lambda: np.array([(*p.xy, 0.15) for p in pmap.stains("floor") if p.n_obs >= 3]
                                                        ).reshape(-1, 3))
        log.info("Exploring (SPACE = stop)")
        nav.explore(max_time=a.explore)
        if a.patrol > 0:
            nav.patrol(max_time=a.patrol)
    except Abort:
        log.warning("EMERGENCY STOP: mission aborted by SPACE/ESC")
    except KeyboardInterrupt:
        log.warning("Interrupted")
    finally:
        try:
            sess.stop()
        finally:
            if restore_avoid:
                ok = builtin_avoidance(link, True)
                (log.info if ok else log.error)("Built-in obstacle avoidance %s", "back ON" if ok else
                                                "could NOT be switched back on: turn it on in the Unitree app")
    if nav is not None:
        rr, cc = np.nonzero(nav.grid.occupied())
        rec = reconstruct(pmap, walls_xy=nav.grid.to_xy(rr, cc))
        pmap.save(out / "pois.json")
        json.dump({"reconstruction": rec.to_dict(), "navigation": {k: v for k, v in nav.report().items()
                                                                   if k not in ("goals", "collisions")}},
                  open(out / "reconstruction.json", "w"), indent=1, default=float)
        draw(nav, None, pmap, rec, out / "map.png", "Real Go2: points of interest and reconstructed crime path")
        print("\n".join(rec.summary()))
        print(f"wrote {out}")
    link.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
