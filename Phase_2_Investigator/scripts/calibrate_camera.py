#!/usr/bin/env python3
"""Calibrate the Go2's front camera from the Session 0 recordings (data plan D2). The dog is not involved.

    python scripts/calibrate_camera.py                          # all outputs/frames/*_calib recordings
    python scripts/calibrate_camera.py --camera-height 0.41 --tape-rows 612 448
    python scripts/calibrate_camera.py --frames outputs/frames/20261203_101500_calib ...

Reads the recordings made with `record_frames.py --set calib` (real_robot/LAB.md, Session 0):
- **checkerboard** recordings (notes start with "checker"): page 1 of real_robot/print/calibration_sheets.pdf,
  9 x 6 inner corners, 25 mm squares. cv2.findChessboardCorners + calibrateCamera -> K, distortion, RMS
  reprojection error, field of view. Needs at least 8 frames with the board found, from several distances
  and positions in the image.
- **pitch** (notes start with "pitch"): tape across the floor at 1.00 m and 2.00 m in front of the lens. Give
  the image rows of the two tape lines (centre column; read them off the frame in any image viewer) with
  --tape-rows R1 R2. With K and the tape-measured lens height (--camera-height), that gives the pitch; the
  two rows together also give the height by themselves, as a cross-check.
- **scale card** recordings ("scale wall D m"): the resolution at each distance, *derived from K*
  (mm per pixel = distance / focal length), listed next to the frame so it can be checked by eye against the
  card's 1-10 mm bars. Not measured from the card automatically.
Writes outputs/camera_calib/camera.json (used by perception/ground_projection.py) and corners.png (the
detected corners on a few frames). Send camera.json.
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

PATTERN, SQUARE_M = (9, 6), 0.025


def recordings(frames_dirs):
    """[(folder, notes, [image paths])] of calibration recordings."""
    out = []
    for d in frames_dirs:
        d = Path(d)
        meta = d / "metadata.json"
        if not meta.exists():
            continue
        notes = json.loads(meta.read_text()).get("notes", "")
        imgs = sorted((d / "images").glob("*.jpg"))
        if imgs:
            out.append((d, notes, imgs))
    return out


def find_corners(img_paths, max_frames=200):
    """[(path, corners (54, 1, 2))] for frames where the whole board is found; and the image size."""
    found, size = [], None
    step = max(1, len(img_paths) // max_frames)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    for p in img_paths[::step]:
        g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        size = (g.shape[1], g.shape[0])
        ok, c = cv2.findChessboardCorners(g, PATTERN, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
        if ok:
            found.append((p, cv2.cornerSubPix(g, c, (5, 5), (-1, -1), crit)))
    return found, size


def spread(found, size, max_keep=60):
    """Keep at most max_keep frames, spread over the image (near-duplicate consecutive frames add nothing)."""
    if len(found) <= max_keep:
        return found
    cen = np.array([c.reshape(-1, 2).mean(0) / size for _, c in found])
    keep, left = [0], set(range(1, len(found)))
    while len(keep) < max_keep and left:                     # farthest-point sampling of the board centres
        d = np.min(np.linalg.norm(cen[list(left)][:, None] - cen[keep][None], axis=2), axis=1)
        i = list(left)[int(np.argmax(d))]
        keep.append(i)
        left.discard(i)
    return [found[i] for i in sorted(keep)]


def calibrate(found, size):
    obj = np.zeros((PATTERN[0] * PATTERN[1], 3), np.float32)
    obj[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2) * SQUARE_M
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera([obj] * len(found), [c for _, c in found], size, None, None)
    per = []
    for (p, c), rv, tv in zip(found, rvecs, tvecs):
        pr, _ = cv2.projectPoints(obj, rv, tv, K, dist)
        per.append(float(np.sqrt(np.mean(np.sum((pr - c) ** 2, axis=2)))))
    dists = [float(np.linalg.norm(t)) for t in tvecs]
    return float(rms), K, dist.ravel(), per, dists


def pitch_from_rows(K, dist, rows, d=(1.0, 2.0), height=None):
    """Pitch (deg, down > 0) from the image rows of floor lines at distances d in front of the lens.
    With height: one pitch per line (their mean is used). Without: also solve the height from both lines."""
    cx = K[0, 2]
    n = cv2.undistortPoints(np.array([[[cx, r]] for r in rows], np.float64), K, np.asarray(dist, float)).reshape(-1, 2)
    below_axis = np.arctan(n[:, 1])                          # angle of each line below the optical axis
    out = {"rows": list(map(float, rows)), "distances_m": list(d)}
    if height is not None:
        p = [np.arctan2(height, di) - a for di, a in zip(d, below_axis)]
        out["pitch_deg_each"] = [round(float(np.degrees(x)), 2) for x in p]
        out["pitch_deg"] = round(float(np.degrees(np.mean(p))), 2)
    # both lines: atan(h/d1) - a1 = atan(h/d2) - a2  ->  solve h on 0.1-1.0 m
    hs = np.linspace(0.1, 1.0, 9001)
    f = np.arctan2(hs, d[0]) - below_axis[0] - (np.arctan2(hs, d[1]) - below_axis[1])
    i = int(np.argmin(np.abs(f)))
    if abs(f[i]) < 1e-3:
        out["height_from_rows_m"] = round(float(hs[i]), 3)
        out["pitch_deg_from_rows"] = round(float(np.degrees(np.arctan2(hs[i], d[0]) - below_axis[0])), 2)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", nargs="*", help="recording folders (default: outputs/frames/*_calib)")
    ap.add_argument("--camera-height", type=float, help="lens centre above the floor, tape-measured (m)")
    ap.add_argument("--tape-rows", nargs=2, type=float, metavar=("ROW_1M", "ROW_2M"),
                    help="image rows of the 1.00 m and 2.00 m floor tapes in the pitch recording")
    ap.add_argument("--forward", type=float, help="lens ahead of the body origin (m), if measured")
    ap.add_argument("--out", default=str(ROOT / "outputs/camera_calib"))
    a = ap.parse_args()
    dirs = a.frames or sorted(str(p) for p in (ROOT / "outputs/frames").glob("*_calib"))
    recs = recordings(dirs)
    if not recs:
        raise SystemExit("No calibration recordings found (outputs/frames/*_calib with images). Record them first: "
                         "real_robot/LAB.md, Session 0, steps 0.3-0.6 (record_frames.py --set calib).")
    checker = [r for r in recs if r[1].lower().startswith("checker")] or recs       # unlabelled: try them all
    imgs = [p for _, _, ps in checker for p in ps]
    print(f"{len(recs)} calibration recordings; looking for the 9x6 board in {len(imgs)} frames of "
          f"{len(checker)} recording(s) ...", flush=True)
    found, size = find_corners(imgs)
    if len(found) < 8:
        raise SystemExit(f"The board was found in only {len(found)} frames (need >= 8). Re-record step 0.4: the "
                         "whole board in view, sharp, flat on card, at several distances and image positions.")
    used = spread(found, size)
    rms, K, dist, per, dists = calibrate(used, size)
    W, Hh = size
    res = {"image_size": [W, Hh], "K": K.round(3).tolist(), "dist": dist.round(5).tolist(),
           "rms_px": round(rms, 3), "frames_with_board": len(found), "frames_used": len(used),
           "per_frame_rms_px": {"median": round(float(np.median(per)), 3), "max": round(float(np.max(per)), 3)},
           "board_distance_m": {"min": round(min(dists), 2), "max": round(max(dists), 2)},
           "hfov_deg": round(float(np.degrees(2 * np.arctan(W / 2 / K[0, 0]))), 2),
           "vfov_deg": round(float(np.degrees(2 * np.arctan(Hh / 2 / K[1, 1]))), 2),
           "camera_height_m": a.camera_height, "pitch_deg": None, "sources": [str(r[0]) for r in checker]}
    if a.forward is not None:
        res["forward_m"] = a.forward
    if a.tape_rows:
        pr = pitch_from_rows(K, dist, a.tape_rows, height=a.camera_height)
        res["pitch"] = pr
        res["pitch_deg"] = pr.get("pitch_deg", pr.get("pitch_deg_from_rows"))
        if a.camera_height is None and "height_from_rows_m" in pr:
            res["camera_height_m"] = pr["height_from_rows_m"]
    scale = []
    for d, notes, ps in recs:
        m = re.search(r"scale\s+(wall|floor)\s+([0-9.]+)", notes.lower())
        if m:
            z = float(m.group(2))
            scale.append({"recording": str(d), "surface": m.group(1), "distance_m": z,
                          "mm_per_px_from_K": round(z / K[0, 0] * 1000, 2) if m.group(1) == "wall" else None})
    if scale:
        res["scale_card"] = {"note": "mm per pixel derived from K (distance / focal length) for a card facing the "
                                     "camera; floor cards are seen at a slant (no single value)", "recordings": scale}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "camera.json").write_text(json.dumps(res, indent=1))
    tiles = []
    for p, c in used[:: max(1, len(used) // 4)][:4]:
        im = cv2.imread(str(p))
        cv2.drawChessboardCorners(im, PATTERN, c, True)
        tiles.append(cv2.resize(im, (W // 2, Hh // 2)))
    while len(tiles) < 4:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(out / "corners.png"), np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]))
    print(f"K: fx {K[0, 0]:.1f} fy {K[1, 1]:.1f} cx {K[0, 2]:.1f} cy {K[1, 2]:.1f}  ({W}x{Hh}); "
          f"FOV {res['hfov_deg']} x {res['vfov_deg']} deg; RMS {rms:.2f} px over {len(used)} frames")
    if res.get("pitch_deg") is not None:
        print(f"pitch {res['pitch_deg']} deg (down), camera height {res['camera_height_m']} m")
    if rms > 1.0:
        print("WARN: RMS above 1 px: blurred or bent board frames? Check corners.png and re-record step 0.4.")
    print(f"-> {out / 'camera.json'}")


if __name__ == "__main__":
    main()
