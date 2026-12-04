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

from real.go2_session import RealGo2Session, load_proximity_guard  # noqa: E402
pg = load_proximity_guard()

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


def test_vinyl_settings_keep_floor_and_wall_vinyl_drop_faint_wall_red():
    """real_go2.yaml's `detector` section (red vinyl): vinyl-red patches on the floor and on a wall (LiDAR points
    there) are found and placed where they are; a faint red patch on the wall (cabinet clutter) is dropped."""
    import cv2
    from perception.poi_detector import POIDetector, POIDetectorConfig
    from real.investigation import detector_kw
    wall = np.array([[2.5, y, z] for y in np.linspace(-1.5, 1.5, 61) for z in np.linspace(-0.25, 1.2, 30)])
    s = session(wall, pose=(0.0, 0.0, 0.3, 0.0))
    W, H = CFG["camera"]["width"], CFG["camera"]["height"]
    probe = s.camera()
    uvs = probe.project(np.array([[1.5, 0.2, 0.0], [2.5, -0.5, 0.6], [2.5, 0.6, 0.6]]))[0]
    img = np.full((720, 1280, 3), 170, np.uint8)
    sx, sy = 1280 / W, 720 / H
    colours = ((30, 30, 190), (30, 30, 190), (130, 130, 175))     # BGR: vinyl, vinyl, faint red (S ~65)
    for (u, v), col in zip(uvs, colours):
        cv2.rectangle(img, (int(u * sx) - 22, int(v * sy) - 10), (int(u * sx) + 22, int(v * sy) + 10), col, -1)
    s.link.frame = lambda: (img, 2)
    det = POIDetector(POIDetectorConfig(use_objects=False, **detector_kw(CFG)))
    stains, _ = det.detect_frame(s.camera())
    by = {b.surface: b for b in stains}
    assert len(stains) == 2 and set(by) == {"floor", "wall"}
    assert np.linalg.norm(by["floor"].xyz[:2] - [1.5, 0.2]) < 0.08
    assert np.linalg.norm(by["wall"].xyz - [2.5, -0.5, 0.6]) < 0.15


def test_guard_lets_the_dog_turn_with_15_cm_beside_it():
    """A wall 15 cm off the left side, alongside the body: the old swept-circle rule refused every turn; with the
    footprint check the dog may turn as long as the body stays 10 cm away. The navigator's recovery moves are
    filtered with guard_allows."""
    hw = GUARD["body_half_width_m"]
    wall = np.array([[x, hw + 0.15, z] for x in np.linspace(-0.2, 0.2, 9) for z in (-0.1, 0.0, 0.1)])
    s = session(wall, pose=(0.0, 0.0, 0.3, 0.0))
    s.cmd_vel(0.0, 0.0, 0.4)
    assert "turn" not in s.blocked
    assert s.guard_allows(0.0, 0.0, -0.4) and s.guard_allows(0.2, 0.0, 0.0)
    close = np.array([[GUARD["body_front_m"] - 0.03, hw + 0.08, 0.0]] * 3)   # 8 cm off the front corner
    s.wl.pts = close
    s.cmd_vel(0.0, 0.0, 0.4)
    assert "turn" in s.blocked                                      # would swing the corner into it
    assert s.guard_allows(0.0, 0.0, -0.4)                           # turning the other way moves it away


def test_backs_out_of_a_gap_too_narrow_to_turn_in():
    """Run 20261202_173439: the dog walked into a 0.8 m gap (turning in place needs ~1.0 m with the 10 cm gap)
    and every goal was behind it. Turning on the spot only (PurePursuit.command) pins it there; walking along
    the path backwards / sideways (command_omni) through the real guard gets it out, never within 10 cm."""
    from navigation.local import PurePursuit
    from types import SimpleNamespace
    wall = [(x, y) for x in np.arange(-2.0, 0.75, 0.04) for y in (-0.40, 0.40)] + \
           [(0.70, y) for y in np.arange(-0.4, 0.41, 0.04)]                  # dead end ahead
    wall = np.array([(x, y, z) for x, y in wall for z in (0.15, 0.35)])     # two voxel heights in the guard's band
    path = np.array([[0.0, 0.0], [-1.0, 0.0], [-2.3, 0.0], [-2.6, 1.2]])      # out of the gap, then left

    def drive(omni, steps=600, dt=0.1):
        x, y, yaw = 0.0, 0.0, 0.0
        pp, min_gap = PurePursuit(), np.inf
        for _ in range(steps):
            st = SimpleNamespace(position=np.array([x, y, 0.3]), yaw=yaw)
            if omni:
                vx, vy, wz, done = pp.command_omni(st, path)
            else:
                (vx, wz, done), vy = pp.command(st, path), 0.0
            if done:
                return True, min_gap
            body = pg.odom_to_body(wall, (x, y, 0.3), yaw)
            c = pg.clearances(body, GUARD)
            min_gap = min(min_gap, pg.footprint_gap(body[:, :2], GUARD))
            vx, vy, wz, _ = pg.limit(vx, vy, wz, c, GUARD)
            x += (vx * np.cos(yaw) - vy * np.sin(yaw)) * dt
            y += (vx * np.sin(yaw) + vy * np.cos(yaw)) * dt
            yaw += wz * dt
        return False, min_gap
    assert drive(omni=False)[0] is False                    # the old follower: pinned
    ok, gap = drive(omni=True)
    assert ok and gap >= GUARD["gap_m"] - 0.02


def test_map_gives_wall_depth_where_the_lidar_has_no_points():
    """A wall piece low on a wall must get the wall's depth from the map, not the floor beyond the wall
    (sim buildings: with no LiDAR return there, every wall piece was dropped or put behind the wall)."""
    from navigation.occupancy import OccupancyGrid
    s = session(None, pose=(1.0, 2.0, 0.3, 0.0))          # no LiDAR points at all
    grid = OccupancyGrid(origin=(0.0, 0.0), size=(4.0, 4.0))
    r, c = grid.to_cell(np.array([[2.5, 2.0]]))
    grid.logodds[:, c[0]:c[0] + 2] = 5.0                 # a wall across the room at x = 2.5
    c = CFG["camera"]
    u = c["width"] // 2
    before = s.camera().depth_m.copy()
    s.map_grid = grid
    f = s.camera()
    cam_x = 1.0 + c["translation"][0]
    # a pixel looking slightly down at the wall: height between floor and the map band
    v = next(v for v in range(c["height"] // 2, c["height"]) if np.isfinite(f.depth_m[v, u]) and
             f.backproject(u, v)[2] < 0.35)
    p = f.backproject(u, v)
    assert p[0] == pytest.approx(2.5, abs=0.06) and 0.0 < p[2] < 0.35   # on the wall, not beyond it
    assert not np.isfinite(before[v, u]) or before[v, u] > f.depth_m[v, u] + 0.1
    assert f.depth_m[v, u] == pytest.approx(2.5 - cam_x, abs=0.08)


def test_map_depth_is_not_trusted_beside_a_door_frame():
    """Just past the end of a wall, a far object must not get the wall's depth (it would look vinyl-sized)."""
    from navigation.occupancy import OccupancyGrid
    s = session(None, pose=(1.0, 2.0, 0.3, 0.0))
    grid = OccupancyGrid(origin=(0.0, 0.0), size=(6.0, 4.0))
    r, c = grid.to_cell(np.array([[2.5, 2.0]]))
    grid.logodds[:r[0], c[0]:c[0] + 2] = 5.0              # a wall at x = 2.5 that ends at y = 2.0 (the door is left)
    s.map_grid = grid
    d, beyond = s._map_depth(s.camera_pose(), grid)
    u0 = CFG["camera"]["width"] // 2
    v = CFG["camera"]["height"] // 2 + 40
    assert np.isfinite(d[v, u0 + 150])                   # well inside the wall: trusted
    assert not np.isfinite(d[v, u0 + 5])                 # right beside the wall's end: not trusted


def test_no_floor_depth_behind_a_wall():
    """Below the horizon, a pixel looking at a wall must never get the depth of the floor behind that wall."""
    from navigation.occupancy import OccupancyGrid
    s = session(None, pose=(1.0, 2.0, 0.3, 0.0))
    grid = OccupancyGrid(origin=(0.0, 0.0), size=(8.0, 4.0))
    r, c = grid.to_cell(np.array([[2.5, 2.0]]))
    grid.logodds[:, c[0]:c[0] + 2] = 5.0                 # a wall at x = 2.5 across the view
    s.map_grid = grid
    f = s.camera()
    cam_x = 1.0 + CFG["camera"]["translation"][0]
    ok = np.isfinite(f.depth_m)
    vv, uu = np.nonzero(ok)
    p = f.backproject(uu, vv, f.depth_m[vv, uu])
    assert p[:, 0].max() < 2.5 + 0.06                   # nothing placed beyond the wall
