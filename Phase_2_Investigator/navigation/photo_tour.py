"""Photo tour: after the mission, go back to the most vinyl-like pieces and take one good photo of each.

    shots = photo_tour(nav, cands, out_dir, det, mark)   # out_dir/photo_tour/: <id>.jpg, <id>_crop.jpg, sheet.jpg,
                                                          # photo_tour.json

Which pieces: confirmed and probable ones, and unconfirmed ones whose photos look like the vinyl (similarity >=
min_sim). Nearest first.

Where to stand, planned from the map and the mission's own photos (real dog 2026-12-05: spots chosen from the map
alone looked at a wall piece from behind its cabinet, and at cabinet feet instead of the floor pieces):
- the directions it was actually seen from: the bearing from the piece to the camera of each of its best photos
  (most vinyl-like, closest first). A piece seen from there is in sight from there, and a wall piece faces that way;
- then the wall's normal (wall pieces), then a ring of 16 directions;
- along each direction, 1.3 / 1.1 / 1.5 / 1.7 m out: the first spot that is reachable, has room to turn and has a
  clear line of sight on the map.

At the spot: face the piece, hold still, take the frame and run the vinyl detector on it. The detection nearest
the expected position (within match_m, and vinyl-like) is the piece: its box is ringed and cropped. If none is
found, turn 25 deg left and right and look again; a floor piece below the frame is approached from 0.5 m further
back. If it is still not found, the photo is saved labelled NOT FOUND, with the expected position marked (dashed),
so a wrong photo is never presented as the piece. The navigator drives (the 10 cm guard and SPACE stay active).
"""
from __future__ import annotations

import json
import logging
import math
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


def view_directions(c, n_best=8, ring=16):
    """Unit xy directions from the piece to stand along, best first."""
    p = np.asarray(c.xyz, float)[:2]
    out = []
    good = [s for s in getattr(c, "sightings", []) if getattr(s, "cam_xy", None) is not None]
    good.sort(key=lambda s: (-(s.sim if s.sim is not None else 0.0), float(np.linalg.norm(s.cam_xy - p))))
    for s in good[:n_best]:
        v = np.asarray(s.cam_xy, float)[:2] - p
        if np.linalg.norm(v) > 0.2:
            out.append(v / np.linalg.norm(v))
    n = getattr(c, "normal", None)
    if c.surface == "wall" and n is not None and np.linalg.norm(np.asarray(n)[:2]) > 0.3:
        out.append(np.asarray(n, float)[:2] / np.linalg.norm(np.asarray(n, float)[:2]))
    base = math.atan2(out[0][1], out[0][0]) if out else 0.0
    for k in range(ring):                                # the rest, nearest to the best direction first
        a = base + (k + 1) // 2 * (2 * math.pi / ring) * (1 if k % 2 else -1)
        out.append(np.array([math.cos(a), math.sin(a)]))
    uniq = []
    for v in out:                                        # drop near-duplicates (within ~10 deg)
        if all(float(np.dot(v, u)) < 0.985 for u in uniq):
            uniq.append(v)
    return uniq


def plan_spot(nav, c, dists=(1.3, 1.1, 1.5, 1.7, 0.9), skip_end=0.5):
    """(xy, path m, direction) of the photo spot, or None. The spot must be reachable, leave room to turn
    (nav.room_to_turn) and see the piece on the map; the last skip_end m before the piece are not checked: on the
    real dog a piece's map position is ~0.3-0.5 m off and can sit inside its cabinet's thick LiDAR wall."""
    from navigation.mission_policy import line_of_sight
    g = nav.grid
    nav._dist = g.obstacle_distance()
    fld = nav.field(nav.tight_radius)
    p = np.asarray(c.xyz, float)[:2]
    for v in view_directions(c):
        for d in dists:
            q = p + d * v
            r, cc = g.to_cell(q)
            if not g.inside(r, cc) or not np.isfinite(fld.cum[r, cc]) or not nav.room_to_turn(q):
                continue
            if not bool(line_of_sight(g, q, p, skip_end=skip_end)[0]):
                continue
            return q, float(fld.cum[r, cc] * g.res), v
    return None


def find_piece(det, frame, xyz, mark, match_m=0.7, min_sim=0.35):
    """The detection in this frame that is the piece: (blob, offset m) or (None, None)."""
    from analysis.verify import similarity
    stains, _ = det.detect_frame(frame)
    best = (None, None)
    for b in stains:
        if b.xyz is None:
            continue
        off = float(np.linalg.norm(np.asarray(b.xyz, float) - np.asarray(xyz, float)))
        if off > match_m or (mark and similarity(b, mark) < min_sim):
            continue
        if best[1] is None or off < best[1]:
            best = (b, off)
    return best


def _frame(nav, hold_s):
    t_h = nav.sim.time
    while nav.sim.time - t_h < hold_s:                   # still, for a sharp frame (ticks keep the guard running)
        nav.tick(0.0, 0.0, 0.0)
    for _ in range(10):
        try:
            return nav.sim.camera()
        except RuntimeError:                              # the Wi-Fi video drops frames
            nav.tick(0.0, 0.0, 0.0)
    return None


def _look(nav, det, xyz, mark, hold_s):
    """Take a frame and look for the piece: (frame, blob, offset)."""
    f = _frame(nav, hold_s)
    if f is None:
        return None, None, None
    b, off = find_piece(det, f, xyz, mark)
    return f, b, off


def _rotated(at, target, deg):
    v = np.asarray(target, float)[:2] - at
    a = math.atan2(v[1], v[0]) + math.radians(deg)
    return at + np.linalg.norm(v) * np.array([math.cos(a), math.sin(a)])


def draw(frame, label, blob=None, uv=None, found=True):
    """BGR image: the detection ringed (found) or the expected position dashed (not found); and a crop."""
    import cv2
    img = np.ascontiguousarray(frame.rgb[..., ::-1]).copy()
    H, W = img.shape[:2]
    crop = None
    col = (0, 255, 255) if found else (0, 0, 255)
    if blob is not None:
        x, y, w, h = blob.bbox
        cx, cy, r = x + w // 2, y + h // 2, max(w, h) // 2 + 18
        cv2.circle(img, (cx, cy), r, col, 3)
        k = max(120, 3 * r)
        crop = img[max(cy - k, 0):min(cy + k, H), max(cx - k, 0):min(cx + k, W)].copy()
    elif uv is not None and 0 <= uv[0] < W and 0 <= uv[1] < H:
        u, v = int(uv[0]), int(uv[1])
        for a in range(0, 360, 30):                       # dashed ring: where it was expected
            cv2.ellipse(img, (u, v), (36, 36), 0, a, a + 15, col, 3)
    cv2.rectangle(img, (0, 0), (W, 36), (0, 0, 0), -1)
    cv2.putText(img, label, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.75, col, 2, cv2.LINE_AA)
    return img, crop


def photo_tour(nav, cands, out_dir, det, mark=None, verdicts=("confirmed", "probable"), min_sim=0.5,
               hold_s=1.0, max_time=420.0, turn_deg=25.0):
    import cv2
    out = Path(out_dir) / "photo_tour"
    out.mkdir(parents=True, exist_ok=True)
    todo = [c for c in cands if c.verdict in verdicts or
            (c.verdict == "unconfirmed" and (c.similarity or 0.0) >= min_sim)]
    t0 = nav.sim.time
    shots = []
    for c in tour_order(nav.sim.state().position[:2], todo):
        xyz = np.asarray(c.xyz, float)
        rec = {"id": c.id, "verdict": c.verdict, "surface": c.surface, "similarity": c.similarity,
               "xyz": np.round(xyz, 3).tolist()}
        shots.append(rec)
        if nav.sim.time - t0 > max_time:
            rec["skipped"] = f"tour time limit ({max_time:.0f} s)"
            continue
        plan = plan_spot(nav, c)
        if plan is None:
            rec["skipped"] = "no reachable spot with a clear view of it"
            log.info("photo tour: %s skipped (%s)", c.id, rec["skipped"])
            continue
        spot, path_m, _ = plan
        log.info("photo tour: %s (%s, %s) from (%.2f, %.2f)", c.id, c.verdict, c.surface, *spot)
        ok = nav.go_to(spot, timeout=20.0 + 8.0 * path_m, tol=0.3, final_tol=0.2, stuck_s=5.0)
        if not ok:
            left = float(np.linalg.norm(nav.sim.state().position[:2] - spot))
            ok = nav.go_to(spot, timeout=30.0 + 12.0 * left, tol=0.3, final_tol=0.2, stuck_s=8.0)
        if not ok and float(np.linalg.norm(nav.sim.state().position[:2] - spot)) > 0.5:
            rec.update(reached=False, skipped="could not reach the photo spot")
            log.info("photo tour: %s skipped (%s)", c.id, rec["skipped"])
            continue
        nav.turn_to(xyz[:2], timeout=8.0)
        f, b, off = _look(nav, det, xyz, mark, hold_s)
        tries = ["facing it"]
        if b is None and f is not None:                   # below the frame: step further away (planned)
            uv, z = f.project(xyz)
            if z[0] > 0 and uv[0, 1] >= f.rgb.shape[0]:
                at = nav.sim.state().position[:2]
                away = at + 0.5 * (at - xyz[:2]) / max(float(np.linalg.norm(at - xyz[:2])), 1e-6)
                nav.go_to(away, timeout=15.0, tol=0.3, final_tol=0.15, stuck_s=4.0)
                nav.turn_to(xyz[:2], timeout=8.0)
                f, b, off = _look(nav, det, xyz, mark, hold_s)
                tries.append("0.5 m further back")
        for deg in (turn_deg, -turn_deg):                 # not seen: look a little to each side
            if b is not None:
                break
            at = nav.sim.state().position[:2]
            nav.turn_to(_rotated(at, xyz[:2], deg), timeout=6.0)
            f2, b2, off2 = _look(nav, det, xyz, mark, hold_s)
            tries.append(f"turned {deg:+.0f} deg")
            if b2 is not None:
                f, b, off = f2, b2, off2
        st = nav.sim.state()
        rec.update(reached=True, dog_xy=np.round(st.position[:2], 2).tolist(),
                   distance_m=round(float(np.linalg.norm(st.position[:2] - xyz[:2])), 2), tries=tries)
        if f is None:
            rec["skipped"] = "no camera frame"
            continue
        found = b is not None
        rec["found"] = found
        if found:
            rec.update(offset_m=round(off, 2), detected_xyz=np.round(np.asarray(b.xyz, float), 3).tolist())
            label = f"{c.id} {c.verdict} {c.surface}  found, {rec['distance_m']:.1f} m away"
            img, crop = draw(f, label, blob=b)
        else:
            uv, z = f.project(xyz)
            label = f"{c.id} {c.verdict} {c.surface}  NOT FOUND in this photo (dashed: where expected)"
            img, crop = draw(f, label, uv=uv[0] if z[0] > 0 else None, found=False)
        cv2.imwrite(str(out / f"{c.id}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        rec["photo"] = f"photo_tour/{c.id}.jpg"
        if crop is not None and crop.size:
            cv2.imwrite(str(out / f"{c.id}_crop.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
            rec["crop"] = f"photo_tour/{c.id}_crop.jpg"
        log.info("photo tour: %s %s", c.id, f"found ({off:.2f} m from where expected)" if found else "NOT found")
    json.dump({"shots": shots, "tour_s": round(nav.sim.time - t0, 1)}, open(out / "photo_tour.json", "w"),
              indent=1, default=float)
    contact_sheet(out, shots)
    return shots


def contact_sheet(out, shots, w=640, h=360, cols=2):
    """sheet.jpg: every tour photo, `cols` per row (found ones first)."""
    import cv2
    order = sorted([s for s in shots if s.get("photo")], key=lambda s: not s.get("found"))
    tiles = [cv2.resize(cv2.imread(str(Path(out).parent / s["photo"])), (w, h)) for s in order]
    if not tiles:
        return None
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    cv2.imwrite(str(Path(out) / "sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return Path(out) / "sheet.jpg"


def tour_verdicts(cands, shots):
    """The close photo decides (the old pipeline's revisit, with the photo tour's close, planned photos instead
    of the 2-3.5 m revisit photos that misplaced pieces): found in its close photo -> confirmed; reached and
    photographed but not found -> rejected. Skipped pieces keep their verdict. Returns the changes as text."""
    by_id = {c.id: c for c in cands}
    changed = []
    for s in shots:
        c = by_id.get(s["id"])
        if c is None or not s.get("photo") or "found" not in s:
            continue
        new = "confirmed" if s["found"] else "rejected"
        why = (f"found in its close photo ({s.get('distance_m', 0):.1f} m)" if s["found"]
               else "not found in its close photo")
        if new != c.verdict:
            changed.append(f"{c.id} {c.verdict} -> {new}")
        c.verdict = new
        c.reason = f"{c.reason}; {why}" if c.reason else why
    return changed
