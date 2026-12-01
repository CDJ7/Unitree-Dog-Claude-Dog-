"""Camera calibration (synthetic checkerboards with a known K) and ground projection for a camera without depth."""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from perception.ground_projection import CameraModel, camera_pose, floor_points, locate  # noqa: E402

W, H = 1280, 720
K_TRUE = np.array([[700.0, 0, 640.5], [0, 700.0, 359.5], [0, 0, 1]])


def board_views(out_dir, n=16, seed=0):
    """A record_frames.py-style calibration recording of a 10 x 7 x 25 mm board seen with K_TRUE."""
    ppm = 4.0                                                      # board drawing: 4 px per mm, 20 mm margin
    sq, marg = int(25 * ppm), int(20 * ppm)
    board = np.full((7 * sq + 2 * marg, 10 * sq + 2 * marg), 255, np.uint8)
    for i in range(10):
        for j in range(7):
            if (i + j) % 2 == 0:
                board[marg + j * sq:marg + (j + 1) * sq, marg + i * sq:marg + (i + 1) * sq] = 0
    S = np.array([[1 / (ppm * 1000), 0, -marg / (ppm * 1000)], [0, 1 / (ppm * 1000), -marg / (ppm * 1000)], [0, 0, 1]])
    rng = np.random.default_rng(seed)
    (out_dir / "images").mkdir(parents=True)
    k = 0
    while k < n:
        rv = rng.normal(0, 0.35, 3)
        R, _ = cv2.Rodrigues(rv)
        z = rng.uniform(0.6, 1.3)
        c = np.array([rng.uniform(-0.25, 0.25) * z, rng.uniform(-0.12, 0.12) * z, z])
        t = c - R @ np.array([0.125, 0.0875, 0])                    # board centre at c
        Hm = K_TRUE @ np.c_[R[:, :2], t] @ S
        img = cv2.warpPerspective(board, Hm, (W, H), borderValue=128)
        img = cv2.GaussianBlur(img, (3, 3), 0)
        ok, _ = cv2.findChessboardCorners(img, (9, 6))
        if not ok:
            continue
        cv2.imwrite(str(out_dir / "images" / f"f_{k:06d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        k += 1
    (out_dir / "metadata.json").write_text(json.dumps({"set": "calib", "notes": "checker 1.0 m"}))


def test_calibration_recovers_k(tmp_path):
    rec = tmp_path / "20261201_000000_calib"
    board_views(rec)
    out = tmp_path / "calib"
    r = subprocess.run([sys.executable, str(ROOT / "scripts/calibrate_camera.py"), "--frames", str(rec),
                        "--out", str(out), "--camera-height", "0.41"], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    d = json.loads((out / "camera.json").read_text())
    K = np.array(d["K"])
    assert abs(K[0, 0] / 700.0 - 1) < 0.02 and abs(K[1, 1] / 700.0 - 1) < 0.02
    assert abs(K[0, 2] - 640.5) < 10 and abs(K[1, 2] - 359.5) < 10
    assert d["rms_px"] < 1.0 and d["image_size"] == [W, H]
    assert (out / "corners.png").exists()


def test_no_recordings_is_a_clear_error(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "scripts/calibrate_camera.py"), "--frames", str(tmp_path / "none"),
                        "--out", str(tmp_path / "o")], capture_output=True, text=True)
    assert r.returncode != 0 and "No calibration recordings" in (r.stdout + r.stderr)


def test_pitch_from_tape_rows():
    from scripts.calibrate_camera import pitch_from_rows
    h, pitch = 0.41, np.radians(8.0)
    T = camera_pose((0.0, 0.0), h, 0.0, pitch)
    Tcw = np.linalg.inv(T)
    rows = []
    for dd in (1.0, 2.0):
        pc = Tcw[:3, :3] @ np.array([dd, 0.0, 0.0]) + Tcw[:3, 3]
        rows.append(K_TRUE[1, 1] * pc[1] / pc[2] + K_TRUE[1, 2])
    res = pitch_from_rows(K_TRUE, np.zeros(5), rows, height=h)
    assert abs(res["pitch_deg"] - 8.0) < 0.05
    assert abs(res["height_from_rows_m"] - h) < 0.005 and abs(res["pitch_deg_from_rows"] - 8.0) < 0.1


def test_floor_round_trip_and_session_default():
    m = CameraModel.session_default(W, H)
    assert abs(m.vfov_deg - 56.0) < 1e-6 and abs(m.height_m - 0.36) < 1e-9
    T = camera_pose((1.0, 2.0), 0.41, np.radians(30), np.radians(5))
    Tcw = np.linalg.inv(T)
    pts = np.array([[2.5, 3.0, 0.0], [1.8, 2.9, 0.0], [4.0, 4.5, 0.0]])
    pc = pts @ Tcw[:3, :3].T + Tcw[:3, 3]
    uv = (pc @ K_TRUE.T)[:, :2] / pc[:, 2:3]
    back = floor_points(K_TRUE, T, uv[:, 0], uv[:, 1])
    assert np.allclose(back, pts, atol=1e-6)
    sky = floor_points(K_TRUE, T, [640.0], [0.0])                     # above the horizon: no floor point
    assert np.isnan(sky).all()


def test_locate_floor_vs_wall():
    T = camera_pose((0.0, 0.0), 0.41, 0.0, 0.0)
    ys, zs = np.meshgrid(np.linspace(-1.5, 1.5, 61), np.linspace(0.05, 1.0, 20))
    wall = np.c_[np.full(ys.size, 3.0), ys.ravel(), zs.ravel()]       # LiDAR returns on a wall 3 m ahead
    Tcw = np.linalg.inv(T)
    # a stain on the wall at (3.0, 0.3, 0.25): pixels around its projection
    pc = Tcw[:3, :3] @ np.array([3.0, 0.3, 0.25]) + Tcw[:3, 3]
    u0, v0 = K_TRUE[0, 0] * pc[0] / pc[2] + K_TRUE[0, 2], K_TRUE[1, 1] * pc[1] / pc[2] + K_TRUE[1, 2]
    u, v = np.repeat(u0 + np.arange(-3, 4), 7), np.tile(v0 + np.arange(-3, 4), 7)
    p, n, how = locate(K_TRUE, T, u, v, lidar_world=wall)
    assert how == "lidar" and np.linalg.norm(p - [3.0, 0.3, 0.25]) < 0.08 and n[0] < -0.9
    # a floor stain at (1.5, -0.2, 0): the wall is behind it, so the floor plane wins
    pc = Tcw[:3, :3] @ np.array([1.5, -0.2, 0.0]) + Tcw[:3, 3]
    u0, v0 = K_TRUE[0, 0] * pc[0] / pc[2] + K_TRUE[0, 2], K_TRUE[1, 1] * pc[1] / pc[2] + K_TRUE[1, 2]
    p, n, how = locate(K_TRUE, T, np.array([u0]), np.array([v0]), lidar_world=wall)
    assert how == "floor" and np.linalg.norm(p - [1.5, -0.2, 0.0]) < 1e-6 and n[2] == 1.0


def test_locate_falls_back_to_the_map():
    from navigation.occupancy import OccupancyGrid
    g = OccupancyGrid(origin=(-1.0, -2.0), size=(6.0, 4.0))
    r, c = g.to_cell(np.array([[3.0, y] for y in np.arange(-1.5, 1.5, 0.025)]))
    g.logodds[r, c] = 2.0                                               # a wall at x = 3 on the map
    g.seen[r, c] = True
    T = camera_pose((0.0, 0.0), 0.41, 0.0, 0.0)
    Tcw = np.linalg.inv(T)
    pc = Tcw[:3, :3] @ np.array([3.0, 0.2, 0.6]) + Tcw[:3, 3]           # above the camera: no floor point
    u0, v0 = K_TRUE[0, 0] * pc[0] / pc[2] + K_TRUE[0, 2], K_TRUE[1, 1] * pc[1] / pc[2] + K_TRUE[1, 2]
    p, n, how = locate(K_TRUE, T, np.array([u0]), np.array([v0]), lidar_world=np.zeros((0, 3)), grid=g)
    assert how == "map" and abs(p[0] - 3.0) < 0.06 and abs(p[2] - 0.6) < 0.03
    assert locate(K_TRUE, T, np.array([u0]), np.array([v0]))[2] == "none"
