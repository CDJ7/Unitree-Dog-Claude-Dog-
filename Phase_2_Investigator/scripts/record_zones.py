#!/usr/bin/env python3
"""Record zone-labelled camera frames in the new room, for retraining the zone classifier.
Sensors only: the dog does NOT move by itself. Drive it with the Unitree remote.

    python scripts/record_zones.py --notes "session 1, lights on"            # real dog
    python scripts/record_zones.py --link sim --zone 1 --seconds 10          # rehearsal with the simulator
    python scripts/record_zones.py --map outputs/zone_map/room101 --notes "zones 1"   # AUTO labels (Room 101)

With --map (a map with drawn zones, scripts/import_room_map.py), frames are labelled AUTOMATICALLY with the
zone the dog stands in on that map: at the start you turn the dog one full circle with the remote, it finds
itself on the map (scan matching, start hint from the map), and from then on the zone comes from its
position. Every few seconds the live LiDAR is checked against the map; if the fit drops (odometry drift,
someone in front of the LiDAR), saving pauses until it recovers or you re-run. Keys 1..N / 0 then
override the automatic zone (press `a` to go back to automatic).

Keys, pressed in THIS terminal (no window needed):
  1..N   the dog is now standing in area k (names from real_robot/room_zones.yaml `classes`)
  0      not in any area / between areas: frames are NOT saved
  p      pause / resume saving
  q      quit (Ctrl+C works too)
Label by where the dog STANDS, not where it looks: that is what the map needs (Test 2 lesson).

Each run becomes datasets/room_zones/run_XXX/{images/000000.jpg, states.csv, metadata.json}: Test 2's
record_real.py layout (320 x 240 centred 4:3 crops at record_hz), so Test 2's training code reads it
unchanged (training/train_room_zones.py). Rows are written as they come in: a crash keeps everything so far.
"""
import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import sim_env  # noqa: E402,F401

import numpy as np  # noqa: E402
import yaml  # noqa: E402

CONFIG = ROOT / "real_robot" / "room_zones.yaml"
DATA = ROOT / "datasets" / "room_zones"
COLS = ["t", "frame", "zone_id", "zone", "cmd_vx", "cmd_vy", "cmd_yaw_rate", "base_x", "base_y", "base_yaw"]


def next_run_dir(root):
    root.mkdir(parents=True, exist_ok=True)
    k = 0
    while (root / f"run_{k:03d}").exists():
        k += 1
    return root / f"run_{k:03d}"


def auto_setup(a, s, link, keys, classes):
    """Relocalise on the map while the operator turns the dog a full circle with the remote."""
    import json
    from mapping.localize import align, likelihood_field
    from mapping.zone_map import ZoneMap
    zm, _ = ZoneMap.load(a.map)
    if zm.fixed is None:
        raise SystemExit(f"{a.map} has no drawn zones: make it with scripts/import_room_map.py")
    if list(zm.classes) != list(classes):
        raise SystemExit(f"zone names differ: map {zm.classes} vs config {classes}")
    meta = json.loads((Path(a.map) / "zones.json").read_text())
    st = a.start if a.start is not None else (
        [meta["start_hint"][k] for k in ("x", "y", "yaw_deg", "radius_m", "max_dyaw_deg")] if meta.get("start_hint") else [])
    if st and len(st) not in (3, 5):
        raise SystemExit("--start takes X Y YAW_DEG, or X Y YAW_DEG RADIUS_M MAX_DYAW_DEG")
    st = list(st) + ([1.0, 40.0] if len(st) == 3 else [])
    hint = (st[0], st[1], np.radians(st[2]), st[3], np.radians(st[4])) if st else None
    if hint:
        print(f"Put the dog at the start spot: ({st[0]}, {st[1]}) on the map, facing {st[2]} deg.")
    print("Now TURN THE DOG ONE FULL CIRCLE slowly with the remote (about 15 s), then press Enter here.", flush=True)
    pts, t0 = [], s.time
    while True:
        pts.append(s.odom_points()[::4, :2])
        if a.link == "sim":
            s.step(0.1)
            if s.time - t0 > 2.0:                                  # the simulated LiDAR already sees all round
                break
        else:
            link.advance(0.1)
            if keys.pressed.is_set():
                keys.pressed.clear()
                break
    p = np.vstack(pts)
    x, y, _, yaw, _ = link.pose()
    res = align(zm.grid, p, (x, y), yaw, hint=hint)
    print(f"[relocalise] {res['points']} points, score {res['score']:.2f} -> ({res['x']:.2f}, {res['y']:.2f}), "
          f"heading {np.degrees(res['yaw']):.0f} deg: {'OK' if res['ok'] else 'NOT TRUSTED'}"
          + (f": {res['why']}" if res.get("why") else ""))
    if not res["ok"]:
        s.close()
        raise SystemExit("Could not find the dog on the map. Put it at the start spot, turn a full circle, try again "
                         "(or record with keys, without --map).")
    s.set_map_transform(res["dx"], res["dy"], res["dyaw"])
    return zm, True, likelihood_field(zm.grid)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--link", choices=["go2", "sim"], default="go2")
    ap.add_argument("--iface")
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--data", default=str(DATA), help="where the run_XXX folders go")
    ap.add_argument("--notes", default="")
    ap.add_argument("--zone", type=int, default=0, help="start already labelled as area k (rehearsals)")
    ap.add_argument("--seconds", type=float, default=0.0, help="stop after this long (0 = until q)")
    ap.add_argument("--body-height", type=float, default=0.31)
    ap.add_argument("--map", help="zone map with drawn zones: label frames automatically from the dog's position")
    ap.add_argument("--start", nargs="*", type=float, metavar="X Y YAW_DEG [RADIUS_M MAX_DYAW_DEG]",
                    help="with --map: start hint (default: the map's); --start alone = search the whole map")
    ap.add_argument("--min-fit", type=float, default=0.45, help="with --map: pause saving below this LiDAR fit")
    ap.add_argument("--odom-offset", nargs=3, type=float, default=(0, 0, 0), metavar=("DX", "DY", "DYAW_DEG"),
                    help="--link sim: pretend the dog booted elsewhere (tests --map)")
    a = ap.parse_args()
    import cv2
    from perception.zone_classifier import center43
    from real_robot.session import Go2Link, RealGo2Session, SimLink, TerminalKeys
    cfg = yaml.safe_load(Path(a.config).read_text())
    classes = list(cfg["classes"])
    if not 0 <= a.zone <= len(classes):
        raise SystemExit(f"--zone must be 0..{len(classes)}")
    if a.link == "sim":
        from sim_env.launch import session_from_args
        from sim_env.scenarios.random_sim import write_random
        ns = argparse.Namespace(scenario=str(write_random(1854, env="scenesmith_house_185")), random=None, env=None,
                                spawn=None, no_stains=False, rebuild=False)
        o = a.odom_offset
        link = SimLink(session_from_args(ns)[0], odom_offset=(o[0], o[1], np.radians(o[2])))
    else:
        link = Go2Link(iface=a.iface, control=False)        # sensors only: nothing here can move the dog
    s = RealGo2Session(link, keys=False, body_height=a.body_height)
    keys = TerminalKeys()
    zm = field = None
    auto = False
    if a.map:
        zm, auto, field = auto_setup(a, s, link, keys, classes)
    run_dir = next_run_dir(Path(a.data))
    (run_dir / "images").mkdir(parents=True)
    meta = {"labels": "auto from " + str(a.map) if a.map else "keys", "run": run_dir.name, "scene": "room", "route": {"name": "teleop", "kind": "manual"}, "source": link.name,
            "classes": classes, "record_hz": cfg["record_hz"], "crop": cfg["crop"], "image_size": [320, 240],
            "started": datetime.now().isoformat(timespec="seconds"), "robot": "Unitree Go2 (real)", "notes": a.notes}
    (run_dir / "metadata.json").write_text(json.dumps(meta, indent=1))
    fh = open(run_dir / "states.csv", "w", newline="")
    wr = csv.writer(fh)
    wr.writerow(COLS)
    counts = np.zeros(len(classes), int)
    zone, recording, n = a.zone - 1, True, 0
    fit, fit_ok, next_fit = 1.0, True, 0.0
    period = 1.0 / cfg["record_hz"]
    t0 = s.time
    next_t = t0

    def status():
        lab = classes[zone] if zone >= 0 else "-- none (not saving)"
        mode = (" AUTO" if auto else " KEYS") if zm is not None else ""
        drift = "" if fit_ok else f" DRIFT? fit {fit:.2f}"
        print(f"\r[{'REC' if recording else 'PAUSED'}{mode}{drift}] area: {lab:16s} saved {n:5d}   "
              + "  ".join(f"{i + 1}:{c}={counts[i]}" for i, c in enumerate(classes)) + "   ", end="", flush=True)

    print(f"Recording to {run_dir}\nKeys: " + "  ".join(f"{i + 1}={c}" for i, c in enumerate(classes))
          + "  0=none  p=pause  q=quit.  Drive with the remote.")
    status()
    try:
        while True:
            if a.seconds and s.time - t0 > a.seconds:
                break
            if keys.pressed.is_set():
                k = (keys.key or b"").decode(errors="ignore").lower()
                keys.pressed.clear()
                if k == "q":
                    break
                if k.isdigit() and int(k) <= len(classes):
                    zone, auto = int(k) - 1, False
                elif k == "a" and zm is not None:
                    auto = True
                elif k == "p":
                    recording = not recording
                status()
            if zm is not None and s.time >= next_fit:            # drift check against the map
                next_fit = s.time + 2.0
                pts = s.odom_points()[:, :2]
                if len(pts) > 30:
                    from mapping.localize import fit_score
                    fit = fit_score(zm.grid, s._xy_to_map(pts), field)
                    was, fit_ok = fit_ok, fit >= a.min_fit
                    if was != fit_ok:
                        status()
            if auto:
                st = s.state()
                z_now = zm.zone_at(st.position[:2])[0]
                if z_now != zone:
                    zone = z_now
                    status()
            if s.time >= next_t:
                next_t = max(next_t + period, s.time)
                if recording and zone >= 0 and fit_ok:
                    cam = s.camera()
                    if cam is not None:
                        small = center43(cam.rgb)                  # 320 x 240, as Test 2 saved it
                        cv2.imwrite(str(run_dir / "images" / f"{n:06d}.jpg"),
                                    cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
                        x, y, _, yaw, _ = s._pose() if zm is not None else link.pose()   # map frame with --map
                        wr.writerow([round(s.time - t0, 3), n, zone, classes[zone], 0.0, 0.0, 0.0,
                                     round(x, 3), round(y, 3), round(yaw, 4)])
                        fh.flush()
                        counts[zone] += 1
                        n += 1
                        if n % 25 == 0:
                            status()
            link.advance(0.02) if a.link == "go2" else s.step(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        keys.close()
        fh.close()
        meta.update({"frames": int(n), "frames_per_zone": dict(zip(classes, map(int, counts))),
                     "duration_s": round(s.time - t0, 1)})
        (run_dir / "metadata.json").write_text(json.dumps(meta, indent=1))
        s.close()
        print(f"\nsaved {n} frames -> {run_dir}  " + ", ".join(f"{c}: {k}" for c, k in zip(classes, counts)))


if __name__ == "__main__":
    main()
