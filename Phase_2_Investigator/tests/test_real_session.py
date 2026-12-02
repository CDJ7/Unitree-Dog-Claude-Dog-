"""RealGo2Session (real dog behind the sim interface) against a fake link and a fake LiDAR map: no robot needed."""
import math
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]

from real.go2_session import RealGo2Session  # noqa: E402

CFG = yaml.safe_load(open(ROOT / "real/real_go2.yaml"))
GUARD = yaml.safe_load(open(ROOT.parent / "go2_stream/config.yaml"))["proximity_guard"]


class FakeSport:
    def __init__(self):
        self.calls = []

    def Move(self, vx, vy, wz):
        self.calls.append(("Move", vx, vy, wz))

    def StopMove(self):
        self.calls.append(("StopMove",))


class FakeLink:
    def __init__(self):
        self.sport_client = FakeSport()

    def frame(self):
        return np.full((720, 1280, 3), 200, np.uint8), 1


class FakeWifiLidar:
    """Same attributes main_wifi.WifiLidar exposes: _lock, _pose, _pose_t, body_points()."""

    def __init__(self, pose=(1.0, 2.0, 0.3, 0.0), body_pts=None):
        self._lock = threading.Lock()
        self._pose, self._pose_t = pose, time.monotonic()
        self.pts = np.zeros((0, 3)) if body_pts is None else np.asarray(body_pts, float)

    def body_points(self, max_age_s):
        return self.pts, 1, self._pose_t


def wall_ahead(x, n=30):
    return np.column_stack((np.full(n, x), np.linspace(-0.4, 0.4, n), np.zeros(n)))


def session(pts=None, pose=(1.0, 2.0, 0.3, 0.0)):
    return RealGo2Session(FakeLink(), FakeWifiLidar(pose, pts), CFG, GUARD)


def test_floor_depth_matches_camera_height_and_pitch():
    import copy
    cfg = copy.deepcopy(CFG)                     # a camera tilted down, whatever the calibrated dog has
    cfg["camera"].update(pitch_deg=10.0, yaw_deg=0.0)
    s = RealGo2Session(FakeLink(), FakeWifiLidar((1.0, 2.0, 0.3, 0.0), None), cfg, GUARD)
    f = s.camera()
    c = cfg["camera"]
    h_cam = cfg["world"]["body_height_m"] + c["translation"][2]
    expect = h_cam / math.sin(math.radians(c["pitch_deg"]))          # centre ray hits the floor here
    v, u = c["height"] // 2, c["width"] // 2
    assert f.depth_m[v, u] == pytest.approx(expect, rel=0.02)
    p = f.backproject(u, v)
    assert p[2] == pytest.approx(0.0, abs=0.01)                      # on the floor
    assert p[0] > 1.0 and abs(p[1] - 2.0) < 0.05                     # ahead of the dog at (1, 2) facing +x
    assert np.isinf(f.depth_m[0, u])                                  # top row looks above the horizon


def test_lidar_points_become_a_planar_scan_and_depth():
    s = session(wall_ahead(1.5))
    scan = s.lidar()
    fwd = scan.ranges[np.argmin(np.abs(scan.angles))]
    assert fwd == pytest.approx(1.5, abs=0.05)
    pw = scan.points_world()
    assert np.allclose(pw[:, 0], 2.5, atol=1e-6)                      # world x = dog x + 1.5
    assert np.allclose(pw[:, 2], CFG["world"]["body_height_m"], atol=1e-6)
    f = s.camera()                                                    # the wall shows up in the depth image
    assert np.isfinite(f.depth_m).sum() > 0


def test_guard_blocks_driving_into_a_wall_but_not_backing_off():
    s = session(wall_ahead(GUARD["body_front_m"] + 0.08))
    s.cmd_vel(0.2, 0, 0)
    assert s.blocked == ["forward"] and s.link.sport_client.calls[-1] == ("StopMove",)
    s.cmd_vel(-0.1, 0, 0)
    assert s.link.sport_client.calls[-1][0] == "Move" and s.link.sport_client.calls[-1][1] < 0


def test_no_lidar_means_no_motion():
    s = session()
    s.wl.body_points = lambda max_age_s: None
    s.cmd_vel(0.2, 0, 0.3)
    assert s.link.sport_client.calls[-1] == ("StopMove",)


def test_speed_capped_by_real_limits():
    s = session(np.zeros((0, 3)))
    s.cmd_vel(5.0, 5.0, 5.0)
    _, vx, vy, wz = s.link.sport_client.calls[-1]
    assert (vx, vy, wz) == (CFG["limits"]["vx"], CFG["limits"]["vy"], CFG["limits"]["wz"])


def test_vinyl_settings_keep_floor_marks_and_drop_red_on_walls():
    """real_go2.yaml's `detector` section (red vinyl): a red patch on the floor is found and placed where it is; a
    red patch on a wall (LiDAR points there) is dropped by the floor-only rule."""
    import cv2
    from perception.poi_detector import POIDetector, POIDetectorConfig
    from real.investigation import detector_kw
    wall = np.array([[2.5, y, z] for y in np.linspace(-1.5, 1.5, 61) for z in np.linspace(-0.25, 1.2, 30)])
    s = session(wall, pose=(0.0, 0.0, 0.3, 0.0))
    W, H = CFG["camera"]["width"], CFG["camera"]["height"]
    probe = s.camera()
    (uf, vf), (uw, vw) = probe.project(np.array([[1.5, 0.2, 0.0], [2.5, -0.5, 0.8]]))[0]
    img = np.full((720, 1280, 3), 170, np.uint8)
    sx, sy = 1280 / W, 720 / H
    for u, v in ((uf, vf), (uw, vw)):
        cv2.rectangle(img, (int(u * sx) - 22, int(v * sy) - 10), (int(u * sx) + 22, int(v * sy) + 10), (30, 30, 190), -1)
    s.link.frame = lambda: (img, 2)
    det = POIDetector(POIDetectorConfig(use_objects=False, **detector_kw(CFG)))
    stains, _ = det.detect_frame(s.camera())
    assert len(stains) == 1
    assert stains[0].surface == "floor"
    assert np.linalg.norm(stains[0].xyz[:2] - [1.5, 0.2]) < 0.08
