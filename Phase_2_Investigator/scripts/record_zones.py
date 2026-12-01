#!/usr/bin/env python3
"""Record zone-labelled camera frames in the new room, for retraining the zone classifier.
Sensors only: the dog does NOT move by itself. Drive it with the Unitree remote.

    python scripts/record_zones.py --notes "session 1, lights on"            # real dog
    python scripts/record_zones.py --link sim --zone 1 --seconds 10          # rehearsal with the simulator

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
        link = SimLink(session_from_args(ns)[0])
    else:
        link = Go2Link(iface=a.iface, control=False)        # sensors only: nothing here can move the dog
    s = RealGo2Session(link, keys=False, body_height=a.body_height)
    keys = TerminalKeys()
    run_dir = next_run_dir(Path(a.data))
    (run_dir / "images").mkdir(parents=True)
    meta = {"run": run_dir.name, "scene": "room", "route": {"name": "teleop", "kind": "manual"}, "source": link.name,
            "classes": classes, "record_hz": cfg["record_hz"], "crop": cfg["crop"], "image_size": [320, 240],
            "started": datetime.now().isoformat(timespec="seconds"), "robot": "Unitree Go2 (real)", "notes": a.notes}
    (run_dir / "metadata.json").write_text(json.dumps(meta, indent=1))
    fh = open(run_dir / "states.csv", "w", newline="")
    wr = csv.writer(fh)
    wr.writerow(COLS)
    counts = np.zeros(len(classes), int)
    zone, recording, n = a.zone - 1, True, 0
    period = 1.0 / cfg["record_hz"]
    t0 = s.time
    next_t = t0

    def status():
        lab = classes[zone] if zone >= 0 else "-- none (not saving)"
        print(f"\r[{'REC' if recording else 'PAUSED'}] area: {lab:22s} saved {n:5d}   "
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
                    zone = int(k) - 1
                elif k == "p":
                    recording = not recording
                status()
            if s.time >= next_t:
                next_t = max(next_t + period, s.time)
                if recording and zone >= 0:
                    cam = s.camera()
                    if cam is not None:
                        small = center43(cam.rgb)                  # 320 x 240, as Test 2 saved it
                        cv2.imwrite(str(run_dir / "images" / f"{n:06d}.jpg"),
                                    cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
                        x, y, _, yaw, _ = link.pose()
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
