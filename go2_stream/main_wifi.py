#!/usr/bin/env python3
"""Go2 camera + LiDAR + keyboard teleop over Wi-Fi (WebRTC), for when the dog is on a router.

The Ethernet version (main.py) uses the Unitree SDK over DDS, which the Go2 only serves on its wired port.
Over Wi-Fi this uses the same WebRTC link as the phone app (Test2/real_go2/sources.py, WebRTCLink):
camera + sport commands, plus the dog's LiDAR voxel map (rt/utlidar/voxel_map_compressed), shown in
Test 1's LiDAR viewer. Driving is Test 1's teleop (teleop.py), so the keys and safety limits are the same.

Obstacles: the dog's built-in avoidance stops too far away for a small room and has no distance setting, so
while this runs it is switched OFF and our LiDAR proximity guard (proximity_guard.py, config.yaml
proximity_guard) keeps gap_m from the body instead; the built-in one is switched back on at exit. The LiDAR map
only arrives while the dog is standing (press R). --no-guard leaves the built-in avoidance alone.

    python main_wifi.py --ip 192.168.0.10            # dog in STA mode on the router
    python main_wifi.py --ap                         # laptop on the dog's own hotspot
    python main_wifi.py --ip 192.168.0.10 --no-control   # view only

Close the Unitree app first: the dog accepts one WebRTC client.
"""
import argparse
import asyncio
import logging
import os
import signal
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "Test2"))
from real_go2.sources import WebRTCLink, cycle_speed, start_teleop  # noqa: E402
import proximity_guard  # noqa: E402
from proximity_guard import odom_to_body, yaw_from_quaternion  # noqa: E402

log = logging.getLogger("main_wifi")


class WifiLidar:
    """LiDAR voxel map over the WebRTC data channel, decoded to an (N, 3) array of points in metres
    (the dog's odometry frame: the map builds up around the dog as it moves)."""

    def __init__(self, link, timeout_s=15.0):
        self.link = link
        self._lock = threading.Lock()
        self._pts, self._seq, self._t = None, 0, 0.0
        self._pose, self._pose_t = None, 0.0     # (x, y, z, yaw) in the same odometry frame as the map
        asyncio.run_coroutine_threadsafe(self._start(), link.loop).result(timeout=timeout_s)

    async def _start(self):
        from unitree_webrtc_connect.constants import RTC_TOPIC
        dc = self.link.conn.datachannel
        dc.set_decoder("native")                 # numpy points, not the browser mesh format
        await dc.disableTrafficSaving(True)       # the library says to do this before subscribing to the LiDAR
        dc.pub_sub.publish_without_callback(RTC_TOPIC["ULIDAR_SWITCH"], "on")
        dc.pub_sub.subscribe(RTC_TOPIC["ULIDAR_ARRAY"], self._on_msg)
        dc.pub_sub.subscribe(RTC_TOPIC["ROBOTODOM"], self._on_pose)       # ~19 Hz, frame "odom"
        log.info("Subscribed to %s and %s", RTC_TOPIC["ULIDAR_ARRAY"], RTC_TOPIC["ROBOTODOM"])

    def _on_pose(self, msg):
        try:
            p = msg["data"]["pose"]
            q = p["orientation"]
            pose = (float(p["position"]["x"]), float(p["position"]["y"]), float(p["position"]["z"]),
                    yaw_from_quaternion(q["x"], q["y"], q["z"], q["w"]))
        except Exception:                        # noqa: BLE001
            return
        with self._lock:
            self._pose, self._pose_t = pose, time.monotonic()

    def body_points(self, max_age_s):
        """(latest map points in the body frame, LiDAR seq, pose time), or None if either is older than max_age_s."""
        now = time.monotonic()
        with self._lock:
            pts, seq, t, pose, pt = self._pts, self._seq, self._t, self._pose, self._pose_t
        if pts is None or pose is None or now - t > max_age_s or now - pt > max_age_s:
            return None
        return odom_to_body(pts, pose[:3], pose[3]), seq, pt

    def _on_msg(self, msg):
        try:
            pts = np.asarray(msg["data"]["data"]["points"], dtype=np.float64).reshape(-1, 3)
        except Exception as e:                   # noqa: BLE001 - one bad message must not stop the stream
            log.warning("Could not decode a LiDAR message: %s", e)
            return
        with self._lock:
            self._pts, self._seq, self._t = pts, self._seq + 1, time.monotonic()

    def get(self):
        with self._lock:
            return self._pts, self._seq, self._t


class Guard:
    """teleop.velocity_filter: proximity_guard.limit() on the latest LiDAR map (config.yaml proximity_guard)."""

    def __init__(self, wl, cfg):
        self.wl, self.cfg = wl, cfg
        self._key = None
        self.clear = None
        self.blocked = []
        self._last_log = 0.0

    def __call__(self, vx, vy, wz):
        got = self.wl.body_points(self.cfg["max_age_s"])
        if got is None:
            self.clear, self._key = None, None
        elif (got[1], got[2]) != self._key:      # new scan or new pose: recompute
            self._key = (got[1], got[2])
            self.clear = proximity_guard.clearances(got[0], self.cfg)
        vx, vy, wz, self.blocked = proximity_guard.limit(vx, vy, wz, self.clear, self.cfg)
        if self.blocked and time.monotonic() - self._last_log > 1.0:
            self._last_log = time.monotonic()
            log.info("Guard blocked %s (%s)", ", ".join(self.blocked), proximity_guard.describe(self.clear))
        return vx, vy, wz

    def lines(self):
        out = [proximity_guard.describe(self.clear)]
        if self.blocked:
            out.append("BLOCKED: " + ", ".join(self.blocked))
        return out


def builtin_avoidance(link, enable=None, timeout_s=10.0):
    """Read (enable=None) or set the dog's built-in obstacle avoidance. Returns the state read, or None."""
    from unitree_webrtc_connect.constants import RTC_TOPIC

    async def call():
        req = {"api_id": 1002} if enable is None else {"api_id": 1001, "parameter": {"enable": bool(enable)}}
        r = await link.conn.datachannel.pub_sub.publish_request_new(RTC_TOPIC["OBSTACLES_AVOID"], req)
        if enable is None:
            import json
            return bool(json.loads(r["data"]["data"])["enable"])
        return r["data"]["header"]["status"]["code"] == 0

    try:
        return asyncio.run_coroutine_threadsafe(call(), link.loop).result(timeout=timeout_s)
    except Exception as e:                       # noqa: BLE001
        log.warning("Built-in obstacle avoidance %s failed: %s", "read" if enable is None else "set", e)
        return None


def parse_args():
    ap = argparse.ArgumentParser(description="Go2 camera + LiDAR + keyboard teleop over Wi-Fi (WebRTC)")
    ap.add_argument("--ip", help="the dog's IP on the router (STA mode)")
    ap.add_argument("--ap", action="store_true", help="laptop is on the dog's own Wi-Fi hotspot")
    ap.add_argument("--aes-key", help="needed on Go2 firmware >= 1.1.15 (or set GO2_AES_KEY)")
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    ap.add_argument("--no-control", action="store_true", help="view only: never send motion commands")
    ap.add_argument("--no-lidar", action="store_true")
    ap.add_argument("--speed", choices=["slow", "medium", "fast"], default="slow",
                    help="starting speed preset (G cycles it while running)")
    ap.add_argument("--max-speed", type=float, help="override the preset's forward speed limit, m/s")
    ap.add_argument("--viewer", choices=["open3d", "topdown"])
    ap.add_argument("--no-guard", action="store_true",
                    help="no LiDAR proximity guard; the dog's built-in obstacle avoidance is left as it is")
    a = ap.parse_args()
    if not a.ip and not a.ap:
        ap.error("give --ip <dog's IP on the router> or --ap")
    return a


def main():
    a = parse_args()
    # The WebRTC library logs every data-channel message at INFO on the root logger: keep that at WARNING.
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    for name in ("main_wifi", "teleop", "real_go2", "lidar", "camera"):
        logging.getLogger(name).setLevel(logging.INFO)
    cfg = yaml.safe_load(open(a.config))
    if a.viewer:
        cfg["lidar"]["viewer"] = a.viewer
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))

    import lidar as lidar_mod
    from camera import draw_overlay

    log.info("Connecting to the Go2 over Wi-Fi (%s)...", "its hotspot" if a.ap else a.ip)
    link = WebRTCLink(ip=a.ip, ap=a.ap, aes_key=a.aes_key or os.environ.get("GO2_AES_KEY"))
    log.info("Connected")
    tele = viewer = wl = guard = None
    restore_avoid = None                         # built-in avoidance state to put back on exit
    try:
        if not a.no_lidar:
            wl = WifiLidar(link)
            viewer = lidar_mod.make_viewer(cfg["lidar"])
        tele = start_teleop(link, cfg, a)
        if tele is None:
            log.info("View-only mode: no motion commands will be sent")
        elif a.no_guard or wl is None:
            log.warning("No proximity guard%s: the dog's built-in obstacle avoidance is left as it is",
                        "" if a.no_guard else " (needs the LiDAR)")
        else:
            guard = Guard(wl, cfg["proximity_guard"])
            tele.velocity_filter = guard         # installed before the built-in avoidance goes off
            was_on = builtin_avoidance(link)
            if was_on and builtin_avoidance(link, False):
                restore_avoid = True
                log.info("Built-in obstacle avoidance OFF while this runs (restored on exit)")
            elif was_on:
                log.warning("Could not switch the built-in obstacle avoidance off: it may still stop the dog early")
            log.info("Proximity guard ON: %.2f m from the body + %.1f s x speed",
                     cfg["proximity_guard"]["gap_m"], cfg["proximity_guard"]["reaction_s"])

        cam_win = cfg["camera"]["window"]
        cv2.namedWindow(cam_win, cv2.WINDOW_NORMAL)
        placeholder = np.zeros((360, 640, 3), np.uint8)
        cv2.putText(placeholder, "waiting for camera...", (150, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 200, 200), 2)
        shown, last_cam_seq, last_lidar_seq, last_view = None, 0, 0, 0.0
        view_period = 1.0 / cfg["lidar"]["view_hz"]

        while True:
            now = time.monotonic()
            snap = tele.snapshot() if tele else {"vx": 0, "vy": 0, "vyaw": 0, "scale": 0, "status": "view-only"}

            frame, seq = link.frame()
            if frame is not None and seq != last_cam_seq:
                last_cam_seq, shown = seq, frame
            extra = list(link.status_lines())
            if wl is not None:
                pts, lseq, lt = wl.get()
                extra.append(f"lidar: {len(pts)} pts, {now - lt:.1f} s ago" if pts is not None else "lidar: waiting...")
            if guard is not None:
                extra += guard.lines()
                if pts is not None and lseq != last_lidar_seq and now - last_view >= view_period:
                    last_lidar_seq, last_view = lseq, now
                    try:
                        viewer.update(lidar_mod.prepare_points(pts, cfg["lidar"]), extra)
                    except Exception as e:      # noqa: BLE001
                        log.warning("Could not display the point cloud: %s", e)
            cv2.imshow(cam_win, draw_overlay(shown if shown is not None else placeholder, link.fps(),
                                             (snap["vx"], snap["vy"], snap["vyaw"]), snap["scale"], snap["status"], extra))
            if viewer is not None and viewer.pump() is False:
                log.info("LiDAR window closed")
                break

            k = cv2.waitKey(5) & 0xFF
            if k == 27:
                log.info("ESC pressed (camera window)")
                break
            if k == ord("g") and tele:
                cycle_speed(tele, cfg)
            if cv2.getWindowProperty(cam_win, cv2.WND_PROP_VISIBLE) < 1:
                log.info("Camera window closed")
                break
            if tele and tele.quit_event.is_set():
                log.info("ESC pressed")
                break
    except KeyboardInterrupt:
        log.info("Interrupted")
    except Exception:
        log.exception("Fatal error")
    finally:
        if tele:
            tele.shutdown()                      # always ends with StopMove
        if restore_avoid:
            ok = builtin_avoidance(link, True)
            (log.info if ok else log.error)("Built-in obstacle avoidance %s", "back ON" if ok else
                                            "could NOT be switched back on: turn it on in the Unitree app")
        if viewer:
            try:
                viewer.close()
            except Exception:                    # noqa: BLE001
                pass
        link.close()
        cv2.destroyAllWindows()
        log.info("Exited cleanly")


if __name__ == "__main__":
    code = 0
    try:
        main()
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)                               # skip teardown of live WebRTC / Open3D threads
