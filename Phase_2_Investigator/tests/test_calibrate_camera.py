"""scripts/calibrate_camera.py: the fit recovers a known camera from noisy floor spots; --write keeps the yaml valid."""
import math
import shutil
from pathlib import Path

import numpy as np
import yaml

from real.go2_session import body_to_cv
from scripts.calibrate_camera import fit, floor_point, project, write_yaml

ROOT = Path(__file__).resolve().parents[1]
W, H = 480, 270


def spots(true, cam_h, noise_px, seed=0):
    pts = np.array([[1.0, 0], [2.0, 0], [0.7, -0.25], [0.7, 0.25], [1.5, -0.6], [1.5, 0.6], [2.8, 0],
                    [2.5, -1.0], [2.5, 1.0]])
    uv, z = project(true, pts, cam_h, W, H)
    assert np.all(z > 0) and np.all((uv[:, 0] > 0) & (uv[:, 0] < W) & (uv[:, 1] > 0) & (uv[:, 1] < H))
    uv = uv + np.random.default_rng(seed).normal(0, noise_px, uv.shape)
    return [{"floor_m": p.tolist(), "uv": q.tolist()} for p, q in zip(pts, uv)]


def test_fit_recovers_pitch_fov_yaw():
    true = (17.0, 112.0, -2.5)
    res = fit(spots(true, 0.36, 0.7), 0.36, W, H, start=(10.0, 100.0, 0.0))
    assert abs(res["pitch_deg"] - true[0]) < 0.6
    assert abs(res["hfov_deg"] - true[1]) < 2.0
    assert abs(res["yaw_deg"] - true[2]) < 0.6
    assert res["median_err_cm"] < 3


def test_floor_point_inverts_project():
    par = (12.0, 95.0, 1.5)
    pts = np.array([[1.2, 0.3], [0.8, -0.4]])
    uv, _ = project(par, pts, 0.4, W, H)
    assert np.allclose(floor_point(par, uv, 0.4, W, H), pts, atol=1e-9)


def test_session_uses_the_same_camera_model():
    """The session's camera pose (body at the floor point below the lens) projects floor spots like the fit."""
    cfg = yaml.safe_load(open(ROOT / "real/real_go2.yaml"))
    par = (14.0, cfg["camera"]["hfov_deg"], 3.0)
    R = body_to_cv(par[0], par[2])
    p_body = np.array([1.5, 0.4, -0.36])
    pc = R.T @ p_body
    f = W / 2 / math.tan(math.radians(par[1]) / 2)
    uv_direct = np.array([f * pc[0] / pc[2] + W / 2, f * pc[1] / pc[2] + H / 2])
    uv_fit, _ = project(par, p_body[None, :2], 0.36, W, H)
    assert np.allclose(uv_direct, uv_fit[0])


def test_write_yaml_round_trip(tmp_path):
    p = tmp_path / "real_go2.yaml"
    shutil.copy(ROOT / "real/real_go2.yaml", p)
    res = {"pitch_deg": 16.4, "hfov_deg": 108.2, "yaw_deg": -1.3}
    write_yaml(p, res, cam_h=0.37, body_h=0.31)
    c = yaml.safe_load(p.read_text())["camera"]
    assert (c["pitch_deg"], c["hfov_deg"], c["yaw_deg"]) == (16.4, 108.2, -1.3)
    assert abs(c["translation"][2] - 0.06) < 1e-9 and c["translation"][0] == 0.28
    assert (tmp_path / "real_go2.yaml.bak").exists()
    write_yaml(p, {"pitch_deg": 15.0, "hfov_deg": 100.0, "yaw_deg": 0.5}, 0.36, 0.31)      # second write: replaces
    c = yaml.safe_load(p.read_text())["camera"]
    assert (c["pitch_deg"], c["hfov_deg"], c["yaw_deg"]) == (15.0, 100.0, 0.5)
    assert p.read_text().count("yaw_deg") == 1
