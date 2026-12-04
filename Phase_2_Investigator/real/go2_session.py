"""The real Go2 (over Wi-Fi) behind the same interface as the simulator's session, so the explorer, the POI
detector and the crime-path reasoning run on the dog unchanged.

  sim session method      real dog
  time / step(dt)         wall clock; step() waits so the navigator runs in real time
  state()                 rt/utlidar/robot_pose (odometry) + velocity from pose differences
  lidar()                 LiDAR voxel map (rt/utlidar/voxel_map_compressed, odometry frame) -> body frame ->
                          720-bin planar scan of the obstacle band, plus the 3-D points
  depth_points()          the same points in the world frame (low-obstacle layer of the map)
  camera() / camera_pose()   front camera frame + a depth image from the floor plane (floor stains) and the
                          LiDAR points projected into the image (walls, furniture); K and mount from real_go2.yaml
  cmd_vel() / stop()      go2_stream's 10 cm LiDAR proximity guard, then SportClient Move / StopMove
  contacts()              none (no touch sensing on the dog: the guard prevents contact instead)

World frame = odometry x, y and yaw, with z measured from the floor (z_body + body_height_m), the convention
the occupancy grid's low-obstacle band expects. UNTESTED on the dog: run with someone ready to press SPACE.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load_proximity_guard():
    """go2_stream/proximity_guard.py, loaded by file path. go2_stream is NOT put on sys.path: its `sim` and
    `perception` packages would shadow the simulator's `sim` (a namespace package) and Phase 2's `perception`."""
    if "proximity_guard" not in sys.modules:
        import importlib.util
        spec = importlib.util.spec_from_file_location("proximity_guard", REPO / "go2_stream/proximity_guard.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["proximity_guard"] = mod
        spec.loader.exec_module(mod)
    return sys.modules["proximity_guard"]

from sim_env.interfaces import CameraFrame, ImuReading, LidarScan, RobotState, pose_matrix  # noqa: E402


def rot_z(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def body_to_cv(pitch_deg, yaw_deg=0.0):
    """Rotation from the OpenCV camera frame (x right, y down, z forward) to the body frame, pitched down by
    pitch_deg, then turned left by yaw_deg (a camera not mounted exactly straight)."""
    base = np.array([[0, 0, 1.0], [-1.0, 0, 0], [0, -1.0, 0]])     # columns: cam x, y, z in body coordinates
    p = math.radians(pitch_deg)
    pitch = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    return rot_z(math.radians(yaw_deg)) @ pitch @ base


class LinkLost(RuntimeError):
    """The dog stopped sending LiDAR for longer than link_lost_s: the mission ends (results are kept)."""


class RealGo2Session:
    link_lost_s = 5.0

    def __init__(self, link, wifi_lidar, cfg, guard_cfg):
        """link: Test2 real_go2.sources.WebRTCLink; wifi_lidar: go2_stream.main_wifi.WifiLidar;
        cfg: real_go2.yaml dict; guard_cfg: go2_stream config.yaml proximity_guard section."""
        self.pg = load_proximity_guard()
        self.link, self.wl, self.cfg, self.guard_cfg = link, wifi_lidar, cfg, guard_cfg
        self.t0 = time.monotonic()
        self._last_step = self.t0
        self._prev = None                       # (t, x, y, yaw) for velocity estimates
        self._vel = (np.zeros(3), 0.0)
        self.cmd = np.zeros(3)
        self.blocked = []                       # what the guard blocked on the last command
        self.map_grid = None                    # occupancy grid for wall depth (camera()); run_mission sets it
        self.h = cfg["world"]["body_height_m"]
        c = cfg["camera"]
        f = c["width"] / 2 / math.tan(math.radians(c["hfov_deg"]) / 2)
        self.K = np.array([[f, 0, c["width"] / 2], [0, f, c["height"] / 2], [0, 0, 1.0]])
        self.T_body_cam = pose_matrix(np.asarray(c["translation"], float),
                                      body_to_cv(c["pitch_deg"], c.get("yaw_deg", 0.0)))

    # ---------------------------------------------------------------- time
    @property
    def time(self):
        return time.monotonic() - self.t0

    def step(self, dt):
        """Hold the command for dt of real time (the navigator's tick)."""
        nxt = self._last_step + dt
        delay = nxt - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        self._last_step = max(nxt, time.monotonic() - dt)

    # ---------------------------------------------------------------- pose
    def _pose(self):
        with self.wl._lock:
            pose, pt = self.wl._pose, self.wl._pose_t
        if pose is None:
            raise RuntimeError("no pose from the dog yet (rt/utlidar/robot_pose)")
        return pose, pt

    def T_world_body(self):
        (x, y, _z, yaw), _ = self._pose()
        return pose_matrix(np.array([x, y, self.h]), rot_z(yaw))

    def state(self):
        (x, y, _z, yaw), pt = self._pose()
        now = self.time
        if self._prev is not None and pt != self._prev[4] and now - self._prev[0] > 0.05:
            dt = now - self._prev[0]
            v = np.array([(x - self._prev[1]) / dt, (y - self._prev[2]) / dt, 0.0])
            w = ((yaw - self._prev[3] + math.pi) % (2 * math.pi) - math.pi) / dt
            self._vel = (v, w)
        if self._prev is None or now - self._prev[0] > 0.05:
            self._prev = (now, x, y, yaw, pt)
        q = np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
        imu = ImuReading(now, np.array([0, 0, self._vel[1]]), np.zeros(3), q)
        return RobotState(now, np.array([x, y, self.h]), q, yaw, self._vel[0], np.array([0, 0, self._vel[1]]),
                          self.cmd.copy(), imu, 1.0)

    # ---------------------------------------------------------------- LiDAR
    def _band_points_body(self):
        got = self.wl.body_points(self.cfg["lidar"]["max_age_s"])
        if got is None:
            return None
        p = got[0]
        c = self.cfg["lidar"]
        return p[(p[:, 2] >= c["z_min"]) & (p[:, 2] <= c["z_max"]) & (np.hypot(p[:, 0], p[:, 1]) <= c["max_range_m"])]

    def lidar(self):
        c = self.cfg["lidar"]
        n = c["bins"]
        ranges = np.full(n, np.inf, np.float32)
        pts = self._band_points_body()
        if pts is None:
            pts = np.zeros((0, 3))
        r = np.hypot(pts[:, 0], pts[:, 1])
        k = ((np.arctan2(pts[:, 1], pts[:, 0]) + math.pi) / (2 * math.pi) * n).astype(int) % n
        ok = r > 0.2
        np.minimum.at(ranges, k[ok], r[ok].astype(np.float32))
        # voxels are 5 cm: at 1.5 m neighbouring points are ~2 deg apart, wider than a 0.5 deg bin, so spread
        # each return over its neighbours or the map would see through walls between voxels
        from scipy.ndimage import minimum_filter1d
        ranges = minimum_filter1d(ranges, size=c["fill_bins"], mode="wrap")
        # a bin with no voxel in the obstacle band is NOT free out to the map's range: at range the band holds few
        # voxels (and the simulated LiDAR is sparser still), so that would clear free space through walls
        return LidarScan(self.time, ranges, -math.pi, 2 * math.pi / n, 0.2, c["max_range_m"], pts.astype(np.float32),
                         self.T_world_body(), "go2_voxel_map", no_return_m=c.get("no_return_free_m", 2.0))

    def depth_points(self):
        pts = self._band_points_body()
        if pts is None or not len(pts):
            return np.zeros((0, 3))
        T = self.T_world_body()
        return pts @ T[:3, :3].T + T[:3, 3]

    def points_world(self, max_range=None):
        """Every LiDAR point (full height, not only the obstacle band) in the world frame: for the 3-D map."""
        got = self.wl.body_points(self.cfg["lidar"]["max_age_s"])
        if got is None or not len(got[0]):
            return np.zeros((0, 3))
        p = got[0]
        if max_range:
            p = p[np.hypot(p[:, 0], p[:, 1]) <= max_range]
        T = self.T_world_body()
        return p @ T[:3, :3].T + T[:3, 3]

    def contacts(self):
        return []

    # ---------------------------------------------------------------- camera
    def camera_pose(self):
        return self.T_world_body() @ self.T_body_cam

    def camera(self):
        import cv2
        c = self.cfg["camera"]
        img, _seq = self.link.frame()
        if img is None:
            raise RuntimeError("no camera frame yet")
        rgb = cv2.resize(img, (c["width"], c["height"]))[..., ::-1].copy()     # link frames are BGR
        T = self.camera_pose()
        depth = self._floor_depth(T)
        grid = getattr(self, "map_grid", None)        # set by the mission (run_mission): walls from the map
        if grid is not None:
            wall, beyond = self._map_depth(T, grid)
            depth = np.minimum(np.where(beyond, np.inf, depth), wall)
        pts = self.depth_points()
        if len(pts):                                   # LiDAR points: walls, furniture (nearest wins)
            Tcw = np.linalg.inv(T)
            pc = pts @ Tcw[:3, :3].T + Tcw[:3, 3]
            pc = pc[pc[:, 2] > 0.1]
            uv = pc @ self.K.T
            u, v = (uv[:, 0] / uv[:, 2]).astype(int), (uv[:, 1] / uv[:, 2]).astype(int)
            r = c["lidar_splat_px"]
            for du in range(-r, r + 1):
                for dv in range(-r, r + 1):
                    uu, vv = u + du, v + dv
                    ok = (uu >= 0) & (uu < c["width"]) & (vv >= 0) & (vv < c["height"])
                    np.minimum.at(depth, (vv[ok], uu[ok]), pc[ok, 2].astype(np.float32))
        return CameraFrame(self.time, rgb, depth, self.K, T, "go2_front")

    def _map_depth(self, T_world_cam, grid, max_range=6.0):
        """Depth of the first occupied map cell along every pixel's ray, for pixels whose ray meets it between
        camera.map_depth_z (world heights, default 0-0.6 m: the LiDAR's obstacle band, where the map's walls
        are known to be). Without it a piece of vinyl low on a wall has no depth whenever the LiDAR has no
        return there (close to a wall the simulated MID-360's lowest ray passes above it; the real voxel map is
        sparse low down): it was dropped, or projected onto the floor beyond the wall. Sim buildings, wall
        pieces: 0/8 found before this. Returns (wall depth, inf elsewhere; mask of pixels whose floor hit lies
        beyond the first wall)."""
        c = self.cfg["camera"]
        z_lo, z_hi = c.get("map_depth_z", (0.0, 0.6))
        W, H = c["width"], c["height"]
        R, cam = T_world_cam[:3, :3], T_world_cam[:3, 3]
        # one horizontal cast per column (the azimuth of a ray barely changes along a column: the camera is level)
        u = np.arange(W) + 0.5
        d_mid = np.stack([(u - self.K[0, 2]) / self.K[0, 0], np.zeros(W), np.ones(W)], -1) @ R.T
        az = np.arctan2(d_mid[:, 1], d_mid[:, 0])
        step = grid.res * 0.5
        t = np.arange(1, int(max_range / step)) * step
        pts = cam[None, None, :2] + np.stack([np.cos(az), np.sin(az)], -1)[:, None, :] * t[None, :, None]
        r, cc = grid.to_cell(pts)
        ok = grid.inside(r, cc)
        occ = grid.occupied()[np.where(ok, r, 0), np.where(ok, cc, 0)] & ok
        dh = np.where(occ.any(1), t[occ.argmax(1)], np.inf)              # horizontal distance to the wall, per column
        dh_raw = dh.copy()
        # beside a depth jump (a door frame, a wall end) the map is not trusted: the LiDAR scan's +-2 deg fill makes
        # walls reach a few cm into door gaps, so a ray just past a door frame stops there while the camera sees
        # through the door; a red object far beyond then got the frame's depth and looked vinyl-sized
        edge_px = int(round(self.K[0, 0] * math.radians(c.get("map_depth_edge_deg", 4.0))))
        if edge_px > 0:
            far = np.where(np.isfinite(dh), dh, max_range + 1.0)
            from scipy.ndimage import maximum_filter1d
            jump = maximum_filter1d(far, size=2 * edge_px + 1, mode="nearest") - far
            dh = np.where(jump > c.get("map_depth_jump_m", 0.4), np.inf, dh)
        v = np.arange(H) + 0.5
        uu, vv = np.meshgrid(u, v)
        d = np.stack([(uu - self.K[0, 2]) / self.K[0, 0], (vv - self.K[1, 2]) / self.K[1, 1], np.ones_like(uu)], -1) @ R.T
        h = np.hypot(d[..., 0], d[..., 1])
        with np.errstate(divide="ignore", invalid="ignore"):
            depth = dh[None, :] / h
            z = cam[2] + d[..., 2] * depth
        # a floor hit further away than the map's first wall in that direction is the floor BEHIND the wall: that
        # pixel's depth is unknown (the floor-plane depth would put whatever is there far beyond the wall)
        with np.errstate(divide="ignore", invalid="ignore"):
            down = d[..., 2] < -1e-3
            floor_h = np.where(down, -cam[2] / d[..., 2], np.inf) * h       # horizontal distance of the floor hit
        beyond = down & (floor_h > dh_raw[None, :] + grid.res)
        wall = np.where(np.isfinite(depth) & (z >= z_lo) & (z <= z_hi), depth, np.inf).astype(np.float32)
        return wall, beyond

    def _floor_depth(self, T_world_cam):
        """Depth of the floor plane (world z = 0) for every pixel looking down at it, inf elsewhere."""
        c = self.cfg["camera"]
        u, v = np.meshgrid(np.arange(c["width"]) + 0.5, np.arange(c["height"]) + 0.5)
        d_cam = np.stack([(u - self.K[0, 2]) / self.K[0, 0], (v - self.K[1, 2]) / self.K[1, 1], np.ones_like(u)], -1)
        d_world_z = d_cam @ T_world_cam[2, :3]                         # world z component of each ray (per unit depth)
        cam_z = T_world_cam[2, 3]
        with np.errstate(divide="ignore", invalid="ignore"):
            depth = np.where(d_world_z < -1e-3, -cam_z / d_world_z, np.inf)
        return np.where(depth < 6.0, depth, np.inf).astype(np.float32)

    # ---------------------------------------------------------------- motion (guard first)
    def cmd_vel(self, vx, vy, wz):
        lim = self.cfg["limits"]
        vx = float(np.clip(vx, -lim["vx"] / 2, lim["vx"]))
        vy = float(np.clip(vy, -lim["vy"], lim["vy"]))
        wz = float(np.clip(wz, -lim["wz"], lim["wz"]))
        got = self.wl.body_points(self.guard_cfg["max_age_s"])
        clear = None if got is None else self.pg.clearances(got[0], self.guard_cfg)
        now = time.monotonic()
        if got is None:                         # the guard blocks motion; a link that stays down ends the run
            self._no_lidar_since = getattr(self, "_no_lidar_since", None) or now
            if now - self._no_lidar_since > self.link_lost_s:
                self.stop()
                raise LinkLost(f"no LiDAR from the dog for {now - self._no_lidar_since:.0f} s (Wi-Fi link lost?)")
        else:
            self._no_lidar_since = None
        vx, vy, wz, self.blocked = self.pg.limit(vx, vy, wz, clear, self.guard_cfg)
        self.cmd = np.array([vx, vy, wz])
        if vx or vy or wz:
            self.link.sport_client.Move(vx, vy, wz)
        else:
            self.link.sport_client.StopMove()

    def guard_allows(self, vx, vy, wz):
        """Would the LiDAR guard pass this command unchanged? (navigator recovery moves are filtered with it)"""
        got = self.wl.body_points(self.guard_cfg["max_age_s"])
        if got is None:
            return False
        clear = self.pg.clearances(got[0], self.guard_cfg)
        return self.pg.limit(vx, vy, wz, clear, self.guard_cfg)[:3] == (vx, vy, wz)

    def stop(self):
        self.cmd = np.zeros(3)
        self.link.sport_client.StopMove()
