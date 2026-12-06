"""Photo tour: after the mission, go back to every piece found and take one clear photo of each.

    shots = photo_tour(nav, cands, out_dir)          # writes out_dir/photo_tour/: <id>.jpg, <id>_crop.jpg,
                                                     # sheet.jpg and photo_tour.json

For each candidate with a kept verdict (confirmed / probable / unconfirmed by default), nearest first:
- pick a standing spot 1.2-1.5 m from the piece (up to 2 m if there is no room closer), reachable, with room to
  turn and a clear line of sight on the map (navigation.mission_policy.check_spot, the same as a check);
- drive there, through the navigator: the 10 cm guard and SPACE / ESC stay active;
- turn to face the piece and hold still for hold_s, so the frame is not blurred. If a floor piece is below the
  frame (the camera sees the floor only from ~0.7 m out), walk (planned) to 0.5 m further away and take it again
  (up to 3 times); if it is beside the frame, turn to it again;
- take the camera frame. The piece's map position is projected into it and marked, and a crop around it is saved.
  The mark shows where the dog *thinks* the piece is. A mark beside the piece shows the position error.

A piece with no reachable spot, or whose spot the dog could not reach (two tries), is listed as skipped with the
reason; its photos from the mission are still in evidence/<id>/. A photo whose camera depth at the mark is much
nearer than the piece is flagged hidden (a wall or furniture in front of it).
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

log = logging.getLogger("photo_tour")


def tour_order(start_xy, cands):
    """Nearest-first order of the candidates' xy (greedy)."""
    left = list(cands)
    at = np.asarray(start_xy, float)[:2]
    out = []
    while left:
        k = int(np.argmin([np.linalg.norm(np.asarray(c.xyz, float)[:2] - at) for c in left]))
        out.append(left.pop(k))
        at = np.asarray(out[-1].xyz, float)[:2]
    return out


def mark_frame(rgb, uv, ok, label, crop_px=160):
    """BGR copy of the frame with the piece's projected position ringed, and a crop around it (or None)."""
    import cv2
    img = np.ascontiguousarray(rgb[..., ::-1]).copy()
    H, W = img.shape[:2]
    crop = None
    if ok:
        u, v = int(round(uv[0])), int(round(uv[1]))
        cv2.circle(img, (u, v), 34, (0, 255, 255), 3)
        x0, y0 = max(u - crop_px, 0), max(v - crop_px, 0)
        crop = img[y0:min(v + crop_px, H), x0:min(u + crop_px, W)].copy()
    cv2.rectangle(img, (0, 0), (W, 34), (0, 0, 0), -1)
    cv2.putText(img, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
    return img, crop


def _take(nav, xyz, hold_s):
    """Hold still, then (frame, uv, z) of the piece in it; frame None if the video gave nothing."""
    t_hold = nav.sim.time
    while nav.sim.time - t_hold < hold_s:             # still, for a sharp frame (ticks keep the guard running)
        nav.tick(0.0, 0.0, 0.0)
    for _ in range(10):
        try:
            frame = nav.sim.camera()
            uv, z = frame.project(xyz)
            return frame, uv[0], float(z[0])
        except RuntimeError:                           # the Wi-Fi video drops frames
            nav.tick(0.0, 0.0, 0.0)
    return None, None, None


def photo_tour(nav, cands, out_dir, verdicts=("confirmed", "probable", "unconfirmed"), dist=(1.2, 1.5),
               far=2.0, hold_s=1.0, max_time=420.0, back_steps=3):
    import cv2

    from navigation.mission_policy import OptionConfig, check_spot
    out = Path(out_dir) / "photo_tour"
    out.mkdir(parents=True, exist_ok=True)
    todo = [c for c in cands if c.verdict in verdicts]
    ocfg = OptionConfig(check_dist=tuple(dist), check_far=far)
    t0 = nav.sim.time
    shots = []
    for c in tour_order(nav.sim.state().position[:2], todo):
        rec = {"id": c.id, "verdict": c.verdict, "surface": c.surface,
               "xyz": np.round(np.asarray(c.xyz, float), 3).tolist()}
        shots.append(rec)
        if nav.sim.time - t0 > max_time:
            rec["skipped"] = f"tour time limit ({max_time:.0f} s)"
            continue
        nav._dist = nav.grid.obstacle_distance()
        fld = nav.field(nav.tight_radius)
        got = check_spot(nav.grid, fld, nav._dist, np.asarray(c.xyz, float)[:2], ocfg)
        if got is None:
            rec["skipped"] = "no reachable spot with a clear view and room to turn"
            log.info("photo tour: %s skipped (%s)", c.id, rec["skipped"])
            continue
        spot = np.asarray(got[0], float)
        log.info("photo tour: %s (%s, %s) from (%.2f, %.2f)", c.id, c.verdict, c.surface, *spot)
        ok = nav.go_to(spot, timeout=20.0 + 8.0 * got[1], tol=0.3, final_tol=0.2, stuck_s=5.0)
        if not ok:                                     # one more try, with more time (sim office: timed out once)
            left = float(np.linalg.norm(nav.sim.state().position[:2] - spot))
            ok = nav.go_to(spot, timeout=30.0 + 12.0 * left, tol=0.3, final_tol=0.2, stuck_s=8.0)
        far_off = float(np.linalg.norm(nav.sim.state().position[:2] - spot))
        if not ok and far_off > 0.5:
            rec.update(reached=False, skipped=f"could not reach the photo spot ({far_off:.1f} m short)")
            log.info("photo tour: %s skipped (%s)", c.id, rec["skipped"])
            continue
        nav.turn_to(np.asarray(c.xyz, float)[:2], timeout=8.0)
        xyz = np.asarray(c.xyz, float)
        frame, uv, z = _take(nav, xyz, hold_s)
        for _ in range(back_steps):                    # floor nearer than ~0.7 m from the lens is out of view:
            if frame is None or not (z > 0 and uv[1] >= frame.rgb.shape[0]):   # below the frame -> move away
                break
            at = nav.sim.state().position[:2]
            away = at - xyz[:2]
            away = at + 0.5 * away / max(float(np.linalg.norm(away)), 1e-6)
            nav.go_to(away, timeout=15.0, tol=0.3, final_tol=0.15, stuck_s=4.0)   # planned: walls behind are fine
            nav.turn_to(xyz[:2], timeout=8.0)
            frame, uv, z = _take(nav, xyz, hold_s)
        if frame is not None and not (z > 0 and 0 <= uv[0] < frame.rgb.shape[1]):   # not facing it: turn again
            log.info("photo tour: %s not in view after the turn; turning again", c.id)
            nav.turn_to(xyz[:2], timeout=12.0)
            frame, uv, z = _take(nav, xyz, hold_s)
        st = nav.sim.state()
        rec.update(reached=bool(ok), dog_xy=np.round(st.position[:2], 2).tolist(),
                   distance_m=round(float(np.linalg.norm(st.position[:2] - np.asarray(c.xyz, float)[:2])), 2))
        if frame is None:
            rec["skipped"] = "no camera frame"
            continue
        H, W = frame.rgb.shape[:2]
        inside = bool(z > 0 and 0 <= uv[0] < W and 0 <= uv[1] < H)
        visible = None                                 # camera depth at the mark ~ the piece's distance: not hidden
        if inside:
            u, v = int(uv[0]), int(uv[1])
            d = frame.depth_m[max(v - 3, 0):v + 4, max(u - 3, 0):u + 4]
            d = d[np.isfinite(d)]
            if d.size:
                visible = bool(np.median(d) > z - 0.35)
        label = (f"{c.id} {c.verdict} {c.surface}  {rec['distance_m']:.1f} m away"
                 + ("  (HIDDEN behind something nearer)" if visible is False else ""))
        img, crop = mark_frame(frame.rgb, uv, inside, label)
        cv2.imwrite(str(out / f"{c.id}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        rec["photo"] = f"photo_tour/{c.id}.jpg"
        rec["in_frame"] = inside
        rec["hidden"] = visible is False                # something nearer stands in front of the mark
        if crop is not None and crop.size:
            cv2.imwrite(str(out / f"{c.id}_crop.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
            rec["crop"] = f"photo_tour/{c.id}_crop.jpg"
    json.dump({"shots": shots, "tour_s": round(nav.sim.time - t0, 1)}, open(out / "photo_tour.json", "w"), indent=1)
    contact_sheet(out, shots)
    return shots


def contact_sheet(out, shots, w=640, h=360, cols=2):
    """sheet.jpg: every tour photo, `cols` per row."""
    import cv2
    tiles = [cv2.resize(cv2.imread(str(Path(out).parent / s["photo"])), (w, h)) for s in shots if s.get("photo")]
    if not tiles:
        return None
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    cv2.imwrite(str(Path(out) / "sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return Path(out) / "sheet.jpg"
