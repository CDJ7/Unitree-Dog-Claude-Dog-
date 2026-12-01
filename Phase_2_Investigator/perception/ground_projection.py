"""Where is a pixel in the world, for a camera without depth? (Real Go2: C3 on the front camera.)

The Go2's front camera gives colour only. A stain detection (a pixel region) is placed in the map by:
- **floor plane:** the pixel's ray from the camera (intrinsics K + distortion, camera height above the
  floor, pitch, and the robot's pose) meets the floor z = 0. Right for floor stains; for a stain on a wall
  or furniture the floor point lies *behind* the true surface.
- **LiDAR:** the robot's LiDAR points (map frame) are projected into the image; the nearest return along the
  region's pixels gives its depth. Right for walls and furniture, which the L1 sees; the floor is not in the
  obstacle cloud.
`locate()` uses both: if a LiDAR return lies clearly in front of the floor point along the same pixels, the
region is on a raised surface or a wall (LiDAR position, normal facing the camera), otherwise on the floor
(floor point, normal up).

The camera model comes from `outputs/camera_calib/camera.json` (scripts/calibrate_camera.py, data plan D2)
when it exists, otherwise from the values `real_robot.session.RealGo2Session` assumes. Conventions: OpenCV
camera axes (x right, y down, z forward), world/map z up, floor at z = 0, yaw about z, pitch > 0 = looking down.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

PHASE2 = Path(__file__).resolve().parents[1]
CALIB = PHASE2 / "outputs" / "camera_calib" / "camera.json"
# what RealGo2Session assumes today (no calibration yet): fovy 56 deg, camera 0.30 m ahead of and 0.05 m above the
# body origin, the floor body_height = 0.31 m below the body origin, no pitch
SESSION_FOVY_DEG, SESSION_CAMERA_XYZ, SESSION_BODY_HEIGHT = 56.0, (0.30, 0.0, 0.05), 0.31


@dataclass
class CameraModel:
    K: np.ndarray                                   # 3x3 intrinsics at (width, height)
    width: int
    height: int
    dist: np.ndarray = field(default_factory=lambda: np.zeros(5))   # OpenCV distortion (k1 k2 p1 p2 k3)
    height_m: float = SESSION_BODY_HEIGHT + SESSION_CAMERA_XYZ[2]    # lens above the floor
    pitch_rad: float = 0.0                          # > 0: tilted down
    forward_m: float = SESSION_CAMERA_XYZ[0]        # lens ahead of the body origin (x in the body frame)
    source: str = "RealGo2Session defaults (not calibrated)"

    @classmethod
    def session_default(cls, width=1280, height=720, fovy_deg=SESSION_FOVY_DEG):
        f = 0.5 * height / np.tan(np.radians(fovy_deg) / 2)
        K = np.array([[f, 0, (width - 1) / 2], [0, f, (height - 1) / 2], [0, 0, 1.0]])
        return cls(K=K, width=width, height=height)

    @classmethod
    def from_json(cls, path=CALIB):
        d = json.loads(Path(path).read_text())
        return cls(K=np.array(d["K"], float), width=int(d["image_size"][0]), height=int(d["image_size"][1]),
                   dist=np.array(d.get("dist", [0] * 5), float), height_m=float(d.get("camera_height_m") or
                                                                              SESSION_BODY_HEIGHT + SESSION_CAMERA_XYZ[2]),
                   pitch_rad=np.radians(float(d.get("pitch_deg") or 0.0)),
                   forward_m=float(d.get("forward_m", SESSION_CAMERA_XYZ[0])), source=str(path))

    @classmethod
    def load(cls, width=1280, height=720):
        """The calibrated model when camera.json exists, else the session's assumption; scaled to (width, height)."""
        m = cls.from_json() if CALIB.exists() else cls.session_default(width, height)
        return m.scaled(width, height)

    def scaled(self, width, height):
        if (width, height) == (self.width, self.height):
            return self
        s = np.diag([width / self.width, height / self.height, 1.0])
        return CameraModel(K=s @ self.K, width=width, height=height, dist=self.dist, height_m=self.height_m,
                           pitch_rad=self.pitch_rad, forward_m=self.forward_m, source=self.source)

    @property
    def hfov_deg(self):
        return float(np.degrees(2 * np.arctan(self.width / 2 / self.K[0, 0])))

    @property
    def vfov_deg(self):
        return float(np.degrees(2 * np.arctan(self.height / 2 / self.K[1, 1])))

    def T_world_cam(self, x, y, yaw):
        """4x4 camera pose (OpenCV axes) for the robot at (x, y, yaw) on the map."""
        return camera_pose(np.array([x, y]) + self.forward_m * np.array([np.cos(yaw), np.sin(yaw)]),
                           self.height_m, yaw, self.pitch_rad)


def camera_pose(xy, height, yaw, pitch):
    """T_world_cam for a camera at (xy, height) looking along yaw, tilted down by pitch, no roll."""
    f = np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), -np.sin(pitch)])      # z_cam
    r = np.array([np.sin(yaw), -np.cos(yaw), 0.0])                                                  # x_cam (right)
    d = np.cross(f, r)                                                                              # y_cam (down)
    T = np.eye(4)
    T[:3, :3] = np.stack([r, d, f], axis=1)
    T[:3, 3] = [xy[0], xy[1], height]
    return T


def undistort(K, dist, u, v):
    """Normalised image coordinates (x/z, y/z) of pixels, distortion removed."""
    uv = np.stack([np.asarray(u, float), np.asarray(v, float)], -1).reshape(-1, 1, 2)
    if dist is None or not np.any(dist):
        n = (uv[:, 0] - K[:2, 2]) / np.diag(K)[:2]
    else:
        import cv2
        n = cv2.undistortPoints(uv.astype(np.float64), K, np.asarray(dist, float)).reshape(-1, 2)
    return n


def rays(K, T_world_cam, u, v, dist=None):
    """Unit ray directions (N, 3) in the world for pixels (u, v), and the camera centre."""
    n = undistort(K, dist, u, v)
    d_cam = np.c_[n, np.ones(len(n))]
    d = d_cam @ T_world_cam[:3, :3].T
    return d / np.linalg.norm(d, axis=1, keepdims=True), T_world_cam[:3, 3]


def floor_points(K, T_world_cam, u, v, dist=None, floor_z=0.0, max_range=8.0):
    """World points (N, 3) where the pixels' rays meet the floor; NaN for rays that don't (at or above the
    horizon, or beyond max_range)."""
    d, c = rays(K, T_world_cam, u, v, dist)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (floor_z - c[2]) / d[:, 2]
    p = c + t[:, None] * d
    bad = ~(d[:, 2] < -1e-6) | (t <= 0) | (np.hypot(p[:, 0] - c[0], p[:, 1] - c[1]) > max_range)
    p[bad] = np.nan
    return p


def lidar_depth(K, T_world_cam, points_world, u, v, dist=None, radius_px=6.0, min_depth=0.2):
    """For each pixel, the camera depth (z) of the nearest LiDAR return projecting within radius_px of it
    (NaN if none). points_world: (M, 3) LiDAR points in the same frame as T_world_cam."""
    P = np.asarray(points_world, float).reshape(-1, 3)
    u, v = np.atleast_1d(np.asarray(u, float)), np.atleast_1d(np.asarray(v, float))
    out = np.full(len(u), np.nan)
    if len(P) == 0:
        return out
    Tcw = np.linalg.inv(T_world_cam)
    pc = P @ Tcw[:3, :3].T + Tcw[:3, 3]
    pc = pc[pc[:, 2] > min_depth]
    if len(pc) == 0:
        return out
    if dist is not None and np.any(dist):
        import cv2
        uv, _ = cv2.projectPoints(pc, np.zeros(3), np.zeros(3), K, np.asarray(dist, float))
        uv = uv.reshape(-1, 2)
    else:
        uv = (pc @ K.T)[:, :2] / pc[:, 2:3]
    from scipy.spatial import cKDTree
    tree = cKDTree(uv)
    for i, nb in enumerate(tree.query_ball_point(np.c_[u, v], radius_px)):
        if nb:
            out[i] = float(pc[nb, 2].min())
    return out


def backproject(K, T_world_cam, u, v, depth, dist=None):
    """World points of pixels at camera depth z (OpenCV z-depth)."""
    n = undistort(K, dist, u, v)
    pc = np.c_[n * np.asarray(depth, float)[:, None], np.asarray(depth, float)]
    return pc @ T_world_cam[:3, :3].T + T_world_cam[:3, 3]


def grid_depth(K, T_world_cam, grid, u, v, dist=None, max_range=6.0, step=None):
    """Camera depth (z) where each pixel's ray first reaches an occupied cell of a 2-D occupancy grid (the
    walls and furniture the LiDAR has mapped), below 2 m height; NaN if none. Fallback when the live LiDAR
    has no return near the pixels (sparse cloud, surfaces above the scan)."""
    d, c = rays(K, T_world_cam, u, v, dist)
    occ = grid.occupied()
    step = step or grid.res * 0.5
    ts = np.arange(0.2, max_range, step)
    out = np.full(len(d), np.nan)
    R = T_world_cam[:3, :3]
    for i, di in enumerate(d):
        p = c + ts[:, None] * di
        p = p[(p[:, 2] > 0.0) & (p[:, 2] < 2.0)]
        if not len(p):
            continue
        r, cc = grid.to_cell(p[:, :2])
        ins = grid.inside(r, cc)
        hit = np.zeros(len(p), bool)
        hit[ins] = occ[r[ins], cc[ins]]
        if hit.any():
            out[i] = float((R.T @ (p[int(np.argmax(hit))] - c))[2])
    return out


def region_pixels(region, step=1, max_px=400):
    """(u, v) of a detector Region's mask pixels (subsampled)."""
    x, y, _, _ = region.bbox
    ys, xs = np.nonzero(region.mask)
    k = max(step, int(np.ceil(len(xs) / max_px)))
    return (x + xs[::k]).astype(float), (y + ys[::k]).astype(float)


def locate(K, T_world_cam, u, v, dist=None, lidar_world=None, floor_z=0.0, tol=0.15, radius_px=12.0, grid=None):
    """Position, normal and method for one region's pixels (u, v) with no camera depth.

    floor: median of the pixels' floor points. LiDAR: median depth of the returns along the pixels. If a LiDAR
    return lies more than `tol` (relative depth, metres) in front of the floor point, the region is on a raised
    surface / wall -> (LiDAR point, normal facing the camera horizontally, "lidar"); else (floor point, up, "floor").
    grid: an OccupancyGrid; where the LiDAR has no return near the pixels, the first occupied map cell along
    the pixels' rays stands in for it (method "map").
    Returns (None, None, "none") when neither applies (e.g. above the horizon with no LiDAR return)."""
    fp = floor_points(K, T_world_cam, u, v, dist, floor_z)
    ok = np.isfinite(fp[:, 0])
    floor_xyz = np.median(fp[ok], axis=0) if ok.any() else None
    lid, how = None, "lidar"
    z = lidar_depth(K, T_world_cam, lidar_world, u, v, dist, radius_px) if lidar_world is not None \
        else np.full(len(np.atleast_1d(u)), np.nan)
    if not np.isfinite(z).any() and grid is not None:
        sub = slice(None, None, max(1, len(np.atleast_1d(u)) // 25))           # a few pixels are enough
        u, v = np.atleast_1d(u)[sub], np.atleast_1d(v)[sub]
        z, how = grid_depth(K, T_world_cam, grid, u, v, dist), "map"
    if np.isfinite(z).any():
        zz = float(np.nanmedian(z))
        lid = np.median(backproject(K, T_world_cam, u[np.isfinite(z)], v[np.isfinite(z)],
                                    np.full(int(np.isfinite(z).sum()), zz), dist), axis=0)
    cam = T_world_cam[:3, 3]
    if lid is not None:
        floor_depth = None if floor_xyz is None else float((np.linalg.inv(T_world_cam) @ np.r_[floor_xyz, 1])[2])
        lid_depth = float((np.linalg.inv(T_world_cam) @ np.r_[lid, 1])[2])
        if floor_depth is None or lid_depth < floor_depth - tol:
            n = cam - lid
            n[2] = 0.0
            return lid, n / max(np.linalg.norm(n), 1e-9), how
    if floor_xyz is not None:
        return floor_xyz, np.array([0.0, 0.0, 1.0]), "floor"
    return None, None, "none"
