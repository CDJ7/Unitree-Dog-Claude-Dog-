#!/usr/bin/env python3
"""Record full-resolution camera frames + pose from the real Go2. Sensors only: the dog does NOT move by itself.

    python scripts/record_frames.py --set train --notes "day 1, set A, lights on"       # real dog, Ethernet
    python scripts/record_frames.py --link sim --seconds 20                             # rehearse with the simulator

No SportClient is created. Drive the dog with the Unitree remote while this runs. Press any key in this
terminal (or Ctrl+C) to stop. It writes outputs/frames/<time>_<set>/:
- images/f_000000.jpg ...: the camera frames at full resolution (the Go2's stream, not the 224 px
  classifier crop that Test 2's record_real.py saves), every --every seconds;
- frames.csv: t, file, odometry pose (x, y, z, yaw), image size;
- map.png: the LiDAR occupancy map with the path, so you can find where each frame was taken;
- metadata.json: set, notes, link, counts.
This is the recorder for real_robot/DATA_COLLECTION.md (stain photos for Roboflow, search-run logs).
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import sim_env  # noqa: E402,F401

import numpy as np  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--link", choices=["go2", "sim"], default="go2")
    ap.add_argument("--iface")
    ap.add_argument("--set", default="train", help="name of the data set this session belongs to (train/valid/test/search)")
    ap.add_argument("--notes", default="", help="free text: day, layout, lighting, which prints are up")
    ap.add_argument("--every", type=float, default=1.0, help="seconds between saved frames")
    ap.add_argument("--seconds", type=float, default=0.0, help="stop after this long (0 = until a key is pressed)")
    ap.add_argument("--quality", type=int, default=95, help="JPEG quality")
    ap.add_argument("--body-height", type=float, default=0.31)
    a = ap.parse_args()
    import cv2
    from mapping.zone_map import ZoneMap
    from navigation.occupancy import OccupancyGrid
    from real_robot.session import Go2Link, RealGo2Session, SimLink
    if a.link == "sim":
        from sim_env.launch import session_from_args
        from sim_env.scenarios.random_sim import write_random
        ns = argparse.Namespace(scenario=str(write_random(1854, env="scenesmith_house_185")), random=None, env=None,
                                spawn=None, no_stains=False, rebuild=False)
        link = SimLink(session_from_args(ns)[0])
    else:
        link = Go2Link(iface=a.iface, control=False)        # sensors only: nothing here can move the dog
    s = RealGo2Session(link, keys=True, body_height=a.body_height)
    out = ROOT / "outputs" / "frames" / f"{time.strftime('%Y%m%d_%H%M%S')}_{a.set}"
    (out / "images").mkdir(parents=True, exist_ok=True)
    st = s.state()
    grid = OccupancyGrid(origin=st.position[:2] - np.array([15.0, 15.0]), size=(30.0, 30.0))
    f = open(out / "frames.csv", "w", newline="")
    w = csv.writer(f)
    w.writerow(["t", "file", "x", "y", "z", "yaw", "width", "height"])
    n, poses, last, size = 0, [], -1e9, None
    print(f"Recording to {out}. Drive with the remote; press any key here to stop.", flush=True)
    t0 = s.time
    try:
        while not (s.keys and s.keys.pressed.is_set()):
            if a.seconds and s.time - t0 > a.seconds:
                break
            grid.update(s.lidar())
            x, y, z, yaw, _ = link.pose()
            poses.append((x, y))
            if s.time - last >= a.every:
                cam = s.camera()
                if cam is not None:
                    name = f"f_{n:06d}.jpg"
                    cv2.imwrite(str(out / "images" / name), cv2.cvtColor(cam.rgb, cv2.COLOR_RGB2BGR),
                                [cv2.IMWRITE_JPEG_QUALITY, a.quality])
                    size = cam.rgb.shape[1::-1]
                    w.writerow([f"{s.time:.2f}", name, f"{x:.3f}", f"{y:.3f}", f"{z:.3f}", f"{yaw:.4f}", *size])
                    f.flush()                                   # a crash keeps everything so far
                    n += 1
                    last = s.time
                    if n % 10 == 0:
                        print(f"  {n} frames, t = {s.time - t0:.0f} s", flush=True)
            link.advance(0.1) if a.link == "go2" else s.step(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        f.close()
        img = ZoneMap(grid, ["-"]).image(np.array(poses) if poses else None, robot=s.state().pose2d)
        cv2.imwrite(str(out / "map.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        meta = {"set": a.set, "notes": a.notes, "link": a.link, "frames": n, "every_s": a.every,
                "image_size": list(size) if size else None, "seconds": round(s.time - t0, 1),
                "started": out.name[:15]}
        (out / "metadata.json").write_text(json.dumps(meta, indent=1))
        s.close()
        print(f"{n} frames -> {out}")


if __name__ == "__main__":
    main()
