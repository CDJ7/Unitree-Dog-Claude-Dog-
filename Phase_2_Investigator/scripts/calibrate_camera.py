#!/usr/bin/env python3
"""Calibrate the Go2 front camera for floor positions: pitch, field of view and yaw, from red vinyl on the floor.

    python scripts/calibrate_camera.py --ip 192.168.0.10 --cam-height 36     # with the dog (never moves)
    python scripts/calibrate_camera.py --fit outputs/calibration/<time>/samples.json --write   # refit offline

Every floor stain's position comes from where its pixel's ray meets the floor, so it depends on the camera's
height, pitch (tilt down) and field of view. real/real_go2.yaml only has guesses (a stain 1 m away moves
~15 cm per 10 deg of pitch error). This measures them:

  1. The dog stands still on a flat floor (standing height, as in a mission). Measure the height of the camera
     lens above the floor (cm) and pass it as --cam-height.
  2. Mark the floor point straight below the camera lens (a piece of tape): all positions are measured from it.
     "forward" = straight ahead of the dog, "left" = to the dog's left (negative = right), both in cm, to the
     CENTRE of the vinyl piece.
  3. First, with the vinyl OUT of view, type "bg": every red thing the camera sees then is ignored later.
     Put ONE piece of red vinyl (10-20 cm) at a spot, type "forward left" and Enter. The script takes ~3 s of
     frames, finds the red region and shows where it found it. Move the piece and repeat: 6-10 spots spread over
     the view - near (60-80 cm) and far (250-300 cm), left and right edges, centre. Nothing else red in view.
  4. Type "fit" (or "done"): pitch, horizontal FOV and yaw are fitted to all spots (least squares on the pixel
     positions); the residuals say how good the fit is, in pixels and cm on the floor. --write puts the values
     in real/real_go2.yaml (the old file is kept as real_go2.yaml.bak).

Outputs: outputs/calibration/<time>/ (samples.json, one annotated frame per spot, result.json).
The dog is never sent a motion command. The lens has some barrel distortion that a pinhole model cannot fit:
residuals of a few cm at the image edges are expected.
"""
import argparse
import json
import math
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))

SUGGESTED = ["100 0", "200 0", "300 0", "150 50", "150 -50", "250 100", "250 -100", "120 30", "120 -30"]


# ---------------------------------------------------------------------- model
def project(params, pts_fl, cam_h, W, H):
    """Pixel (u, v) of floor points (forward, left) in metres from the point below the lens.
    params = (pitch_deg, hfov_deg, yaw_deg)."""
    from real.go2_session import body_to_cv
    pitch, hfov, yaw = params
    R = body_to_cv(pitch, yaw)                        # cam -> body (x fwd, y left, z up)
    p = np.column_stack([pts_fl[:, 0], pts_fl[:, 1], np.full(len(pts_fl), -cam_h)])
    pc = p @ R                                        # body -> cam (R orthonormal)
    f = W / 2 / math.tan(math.radians(hfov) / 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.column_stack([f * pc[:, 0] / pc[:, 2] + W / 2, f * pc[:, 1] / pc[:, 2] + H / 2]), pc[:, 2]


def floor_point(params, uv, cam_h, W, H):
    """Inverse: floor (forward, left) of pixels, NaN above the horizon."""
    from real.go2_session import body_to_cv
    pitch, hfov, yaw = params
    R = body_to_cv(pitch, yaw)
    f = W / 2 / math.tan(math.radians(hfov) / 2)
    d = np.column_stack([(uv[:, 0] - W / 2) / f, (uv[:, 1] - H / 2) / f, np.ones(len(uv))]) @ R.T
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(d[:, 2] < -1e-6, cam_h / -d[:, 2], np.nan)
    return d[:, :2] * t[:, None]


def fit(samples, cam_h, W, H, start=(10.0, 100.0, 0.0), fit_yaw=True):
    from scipy.optimize import least_squares
    pts = np.array([s["floor_m"] for s in samples], float)
    uv = np.array([s["uv"] for s in samples], float)

    def resid(x):
        par = (x[0], x[1], x[2] if fit_yaw else 0.0)
        pr, z = project(par, pts, cam_h, W, H)
        r = (pr - uv).ravel()
        return np.where(np.isfinite(r), r, 1e3)

    x0 = np.array(start if fit_yaw else start[:2], float)
    lo, hi = [-20, 40, -20][:len(x0)], [60, 160, 20][:len(x0)]
    sol = least_squares(resid, x0, bounds=(lo, hi), loss="soft_l1", f_scale=3.0)
    par = (float(sol.x[0]), float(sol.x[1]), float(sol.x[2]) if fit_yaw else 0.0)
    pr, _ = project(par, pts, cam_h, W, H)
    px = np.linalg.norm(pr - uv, axis=1)
    back = floor_point(par, uv, cam_h, W, H)
    cm = np.linalg.norm(back - pts, axis=1) * 100
    # rough 1-sigma uncertainty from the Jacobian
    try:
        J = sol.jac
        cov = np.linalg.inv(J.T @ J) * max(np.sum(sol.fun ** 2) / max(len(sol.fun) - len(x0), 1), 1e-9)
        sd = np.sqrt(np.diag(cov)).tolist()
    except np.linalg.LinAlgError:
        sd = [float("nan")] * len(x0)
    return {"pitch_deg": round(par[0], 2), "hfov_deg": round(par[1], 2), "yaw_deg": round(par[2], 2),
            "sd": [round(v, 2) for v in sd], "rms_px": round(float(np.sqrt(np.mean(px ** 2))), 2),
            "per_spot": [{"floor_cm": [round(v * 100) for v in p], "err_px": round(float(e), 1),
                          "err_cm": round(float(c), 1)} for p, e, c in zip(pts, px, cm)],
            "median_err_cm": round(float(np.nanmedian(cm)), 1), "max_err_cm": round(float(np.nanmax(cm)), 1)}


def report(res, cfg_cam, cam_h, body_h):
    print("\nFit (from %d spots):" % len(res["per_spot"]))
    sd = res["sd"] + [float("nan")] * 3
    print(f"  pitch  {res['pitch_deg']:6.2f} deg  (+-{sd[0]:.2f})   was {cfg_cam['pitch_deg']}")
    print(f"  hfov   {res['hfov_deg']:6.2f} deg  (+-{sd[1]:.2f})   was {cfg_cam['hfov_deg']}")
    print(f"  yaw    {res['yaw_deg']:6.2f} deg  (+-{sd[2]:.2f})   was {cfg_cam.get('yaw_deg', 0.0)}")
    print(f"  camera height {cam_h * 100:.1f} cm -> translation z = {cam_h - body_h:+.3f} m "
          f"(was {cfg_cam['translation'][2]:+.3f})")
    print(f"  residuals: rms {res['rms_px']} px; on the floor median {res['median_err_cm']} cm, "
          f"max {res['max_err_cm']} cm")
    for s in res["per_spot"]:
        flag = "   <- check this spot (moved? measured to the centre?)" if s["err_cm"] > 15 else ""
        print(f"    spot {s['floor_cm']} cm: {s['err_px']:5.1f} px, {s['err_cm']:5.1f} cm{flag}")


def write_yaml(path, res, cam_h, body_h):
    """Update the camera block in place (text edit, so the file's comments stay)."""
    import re
    path = Path(path)
    shutil.copy(path, path.with_suffix(".yaml.bak"))
    s = path.read_text()
    stamp = datetime.now().strftime("%Y-%m-%d")
    s = re.sub(r"(\n  hfov_deg:)\s*[-\d.]+[^\n]*", rf"\1 {res['hfov_deg']}        # calibrated {stamp} "
               r"(scripts/calibrate_camera.py)", s)
    s = re.sub(r"(\n  pitch_deg:)\s*[-\d.]+[^\n]*", rf"\1 {res['pitch_deg']}        # > 0 = tilted down. calibrated "
               rf"{stamp}", s)
    s = re.sub(r"(\n  translation:)\s*\[([-\d.]+),\s*([-\d.]+),\s*[-\d.]+\]",
               lambda m: f"{m.group(1)} [{m.group(2)}, {m.group(3)}, {cam_h - body_h:.3f}]", s)
    if re.search(r"\n  yaw_deg:", s):
        s = re.sub(r"(\n  yaw_deg:)\s*[-\d.]+[^\n]*", rf"\1 {res['yaw_deg']}", s)
    else:
        s = re.sub(r"(\n  pitch_deg:[^\n]*)", rf"\1\n  yaw_deg: {res['yaw_deg']}          # > 0 = camera turned left. "
                   rf"calibrated {stamp}", s, count=1)
    path.write_text(s)
    chk = yaml.safe_load(path.read_text())["camera"]
    assert abs(chk["pitch_deg"] - res["pitch_deg"]) < 1e-6 and abs(chk["hfov_deg"] - res["hfov_deg"]) < 1e-6
    print(f"wrote {path} (previous version: {path.with_suffix('.yaml.bak').name})")


# ---------------------------------------------------------------------- capture
def find_red(det, frames, W, H, min_row=0.4, static=(), static_px=12.0):
    """Median centroid (u, v) of the largest stain region over the frames, in (W, H) pixels, with how consistent
    it was. Frames may be larger than (W, H) (full stream resolution: a flat piece 2 m away is only ~10 x 2 px at
    480 x 270, mostly glare); regions in the top `min_row` of the image cannot be on the floor and are ignored.
    static: (u, v) of red regions that were already there at the previous spot (other red things in the room;
    only the vinyl moves): regions within static_px of one are ignored. Returns (result or None, note, regions)
    where regions = the centroids of every red region seen (the next spot's static set)."""
    cents, areas, n_regions, seen = [], [], [], []
    for rgb in frames:
        sx, sy = W / rgb.shape[1], H / rgb.shape[0]
        blobs, lab = det.stains(rgb)
        blobs = [b for b in blobs if b.bbox[1] + b.bbox[3] / 2 >= min_row * rgb.shape[0]]
        keep = []
        for b in blobs:
            c = ((b.bbox[0] + b.bbox[2] / 2) * sx, (b.bbox[1] + b.bbox[3] / 2) * sy)
            seen.append(c)
            if not any(math.hypot(c[0] - q[0], c[1] - q[1]) < static_px for q in static):
                keep.append(b)
        blobs = keep
        n_regions.append(len(blobs))
        if not blobs:
            continue
        b = max(blobs, key=lambda b: b.area_px)
        ys, xs = np.nonzero(lab == b.region)
        cents.append(((xs.mean() + 0.5) * sx, (ys.mean() + 0.5) * sy))
        areas.append(b.area_px)
    if len(cents) < max(3, len(frames) // 3):
        return None, f"red region found in only {len(cents)}/{len(frames)} frames", seen
    c = np.array(cents)
    med = np.median(c, axis=0)
    spread = float(np.median(np.linalg.norm(c - med, axis=1)))
    note = ""
    if max(n_regions) > 1:
        note = f"(up to {max(n_regions)} new red regions: used the largest; keep other red things out)"
    if spread > 3:
        note += f" (centroid jitter {spread:.1f} px)"
    return {"uv": med.round(2).tolist(), "area_px": int(np.median(areas)), "jitter_px": round(spread, 2),
            "frames_found": len(cents), "frames": len(frames)}, note, seen


def calibration_detector(colour_rules=True):
    """Stain detector for full-resolution frames of ONE red vinyl piece. The colour rules' "vivid red = dyed
    object, not a stain" rule is off (vinyl is vivid red: at 1280 x 720 it has far more than max_vivid_px vivid
    pixels and would be dropped whole); pixel sizes are scaled from 480 x 270 to the full frame."""
    from perception.poi_detector import POIDetector, POIDetectorConfig
    if not colour_rules:
        return POIDetector(POIDetectorConfig(use_objects=False))
    return POIDetector(POIDetectorConfig(use_objects=False, stain_model=None, vivid_sat_min=256, bg_px=55,
                                         merge_px=12, min_dot_px=20))


def grab(link, n, timeout=8.0):
    """n new full-resolution RGB frames."""
    frames, last_seq, t1 = [], None, time.monotonic()
    while len(frames) < n and time.monotonic() - t1 < timeout:
        img, seq = link.frame()
        if img is not None and seq != last_seq:
            last_seq = seq
            frames.append(img[..., ::-1].copy())          # full resolution; centroids are scaled to W x H
        time.sleep(0.05)
    return frames


def capture(a, cfg, out):
    import cv2
    import perception.poi_detector  # noqa: F401  ours first: Test2 has its own `perception` package
    sys.path.append(str(REPO / "Test2"))              # last: nothing of ours is shadowed
    from real_go2.sources import WebRTCLink
    W, H = cfg["camera"]["width"], cfg["camera"]["height"]
    print(f"Connecting to {a.ip} ... (the dog is never sent a motion command)")
    link = WebRTCLink(ip=a.ip)
    det = calibration_detector(a.colour_rules)
    t0 = time.monotonic()
    while link.frame()[0] is None:
        if time.monotonic() - t0 > 15:
            raise SystemExit("No camera frames after 15 s.")
        time.sleep(0.2)
    samples, static, last_regions = [], [], []
    print(__doc__.split("  3.")[1].split("  4.")[0].strip().replace("\n    ", "\n"))
    print(f"\nSuggested spots (forward left, cm): {', '.join(SUGGESTED)}")
    try:
        while True:
            line = input(f"\n[{len(samples)} spots] position 'forward left' in cm, 'bg', 'undo', or 'fit': ").strip()
            if line.lower() in ("fit", "done", "q", "quit"):
                break
            if line.lower() == "undo":
                if samples:
                    print(f"removed {samples.pop()['floor_cm']}")
                static = last_regions                   # it picked the wrong thing: all of it is background
                continue
            if line.lower() == "bg":                    # background: every red thing in view now is not the vinyl
                frames = grab(link, a.frames)
                _, _, static = find_red(det, frames, W, H)
                last_regions = static
                print(f"  background: {len(static)} red region sightings marked as not-the-vinyl")
                continue
            try:
                fwd, left = (float(v) for v in line.replace(",", " ").split())
            except ValueError:
                print("type two numbers, e.g. 150 -40 (150 cm ahead, 40 cm to the right)")
                continue
            frames = grab(link, a.frames)
            got, note, regions = find_red(det, frames, W, H, static=static)
            last_regions = regions
            if got is None:
                print(f"  no usable red region: {note}. Is the vinyl in view and is nothing else red? Try again.")
                continue
            # everything red seen here except the vinyl stays put when the vinyl moves: background for the next spot
            static = [q for q in regions if math.hypot(q[0] - got["uv"][0], q[1] - got["uv"][1]) > 25]
            k = len(samples)
            bgr = cv2.resize(np.ascontiguousarray(frames[-1][..., ::-1]), (W, H))
            u, v = (int(round(x)) for x in got["uv"])
            cv2.drawMarker(bgr, (u, v), (0, 255, 0), cv2.MARKER_CROSS, 20, 2)
            cv2.putText(bgr, f"{fwd:.0f},{left:.0f} cm", (u + 8, v - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            cv2.imwrite(str(out / f"spot{k:02d}.jpg"), bgr)
            samples.append({"floor_cm": [fwd, left], "floor_m": [fwd / 100, left / 100], **got,
                            "image": f"spot{k:02d}.jpg"})
            print(f"  found at pixel ({u}, {v}), {got['area_px']} px, in {got['frames_found']}/{got['frames']} "
                  f"frames {note}  -> {out / samples[-1]['image']}")
            json.dump({"cam_height_m": a.cam_height / 100, "width": W, "height": H, "samples": samples},
                      open(out / "samples.json", "w"), indent=1)
    finally:
        try:
            link.close()
        except Exception:                             # noqa: BLE001
            pass
    return samples


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ip", help="the dog's IP (capture mode)")
    ap.add_argument("--cam-height", type=float, help="camera lens height above the floor, cm (measure it)")
    ap.add_argument("--fit", help="refit a saved samples.json instead of capturing")
    ap.add_argument("--frames", type=int, default=12, help="frames per spot")
    ap.add_argument("--no-yaw", action="store_true", help="fit pitch and FOV only (camera assumed straight)")
    ap.add_argument("--colour-rules", action="store_true", help="find the vinyl with the colour rules, not the U-Net")
    ap.add_argument("--write", action="store_true", help="put the result into real/real_go2.yaml")
    ap.add_argument("--config", default=str(ROOT / "real/real_go2.yaml"))
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    body_h = cfg["world"]["body_height_m"]
    if a.fit:
        d = json.load(open(a.fit))
        samples, cam_h, out = d["samples"], d["cam_height_m"], Path(a.fit).parent
        W, H = d["width"], d["height"]
        if a.cam_height:
            cam_h = a.cam_height / 100
    else:
        if not a.ip or not a.cam_height:
            ap.error("capture needs --ip and --cam-height (cm, lens above the floor); or --fit samples.json")
        out = ROOT / "outputs/calibration" / datetime.now().strftime("%Y%m%d_%H%M%S")
        out.mkdir(parents=True, exist_ok=True)
        samples = capture(a, cfg, out)
        cam_h = a.cam_height / 100
        W, H = cfg["camera"]["width"], cfg["camera"]["height"]
    if len(samples) < 4:
        raise SystemExit(f"{len(samples)} spots: need at least 4 (6-10 spread over the view is better). "
                         f"Saved ones stay in {out}/samples.json")
    c = cfg["camera"]
    res = fit(samples, cam_h, W, H, start=(c["pitch_deg"], c["hfov_deg"], c.get("yaw_deg", 0.0)), fit_yaw=not a.no_yaw)
    res["cam_height_m"] = cam_h
    json.dump(res, open(out / "result.json", "w"), indent=1)
    report(res, c, cam_h, body_h)
    if a.write:
        write_yaml(a.config, res, cam_h, body_h)
    else:
        print(f"\nnot written. To use it: python scripts/calibrate_camera.py --fit {out / 'samples.json'} --write")


if __name__ == "__main__":
    main()
