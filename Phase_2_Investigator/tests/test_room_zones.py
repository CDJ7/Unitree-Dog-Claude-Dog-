"""New-room zone retraining: recordings in Test 2's layout -> Test 2's trainer -> test-session metrics."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def fake_runs(data, n_runs=3, per_zone=12, classes=("area_1", "area_2")):
    """Runs like scripts/record_zones.py writes them: each area a different flat colour (easy to learn)."""
    import cv2
    colours = [(200, 40, 40), (40, 40, 200)]
    for r in range(n_runs):
        d = data / f"run_{r:03d}"
        (d / "images").mkdir(parents=True)
        (d / "metadata.json").write_text(json.dumps({"run": d.name, "scene": "room", "route": {"name": "teleop"},
                                                     "classes": list(classes), "notes": f"fake {r}"}))
        with open(d / "states.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["t", "frame", "zone_id", "zone", "cmd_vx", "cmd_vy", "cmd_yaw_rate", "base_x", "base_y", "base_yaw"])
            n = 0
            for z in range(len(classes)):
                for _ in range(per_zone):
                    img = np.full((240, 320, 3), colours[z], np.uint8)
                    img += np.random.default_rng(n).integers(0, 20, img.shape, dtype=np.uint8)
                    cv2.imwrite(str(d / "images" / f"{n:06d}.jpg"), img)
                    w.writerow([n * 0.2, n, z, classes[z], 0, 0, 0, 0, 0, 0])
                    n += 1


def test_default_real_model_prefers_room_model():
    from perception import zone_classifier as zc
    assert zc.default_real_model() == (zc.ROOM_MODEL if zc.ROOM_MODEL.exists() else zc.REAL_MODEL)


def test_check_needs_three_runs(tmp_path):
    fake_runs(tmp_path / "data", n_runs=2)
    r = subprocess.run([sys.executable, str(ROOT / "training/train_room_zones.py"), "--data", str(tmp_path / "data"),
                        "--check"], capture_output=True, text=True)
    assert r.returncode != 0 and "at least 3" in (r.stdout + r.stderr)


def test_train_and_score(tmp_path):
    import yaml
    cfg = yaml.safe_load((ROOT / "real_robot/room_zones.yaml").read_text())
    cfg["classes"] = ["area_1", "area_2"]
    cfg_p = tmp_path / "cfg.yaml"
    cfg_p.write_text(yaml.safe_dump(cfg))
    fake_runs(tmp_path / "data", per_zone=40)
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, str(ROOT / "training/train_room_zones.py"), "--data", str(tmp_path / "data"),
                        "--config", str(cfg_p), "--model", "smallcnn", "--epochs", "2", "--no-install",
                        "--out", str(out)], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    m = json.loads((out / "test_metrics.json").read_text())
    assert m["test_runs"] == ["run_002"] and m["val_runs"] == ["run_001"] and m["train_runs"] == ["run_000"]
    assert m["test_frames"] == 80 and set(m["per_area"]) == {"area_1", "area_2"}
    assert np.array(m["confusion"]["matrix"]).sum() == 80
    assert (out / "best.pt").exists()
