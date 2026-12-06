"""Review window: every vinyl candidate's photo, a yes / no label for each, and "go to it" for the dog.

    python scripts/review_gui.py outputs/real_mission/<run>        # after a run: photos and labels only
    real_mission.py opens it at the end of a run with the dog still connected: "Go to it" walks the dog there,
    turns it to face the piece and takes a new photo.

Pieces listed: the photo tour's (photo_tour/photo_tour.json), then any other confirmed / probable / unconfirmed
candidate (verification.json) with its best photo from the mission (evidence/<id>/). Labels are written to
<run>/labels.json at every click: {"C0": {"vinyl": true, "verdict": ..., "xyz": [...], "photo": ...}, ...}.

The map panel (left) shows the run's map (live while the dog is connected): open floor white, walls black, the path,
every piece coloured by its label (green vinyl, red not, orange not labelled), the selected piece ringed in yellow and
the dog in blue. Click a piece on the map to select it.

Keys: y = vinyl, n = not vinyl, g = go to it, up / down = previous / next piece.
While the dog walks the window stays live: "Stop dog" ends the move (so do SPACE in the terminal and the remote).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class StopRequested(Exception):
    pass


def load_items(out):
    """[(id, info dict, photo path)] in tour order, then the other candidates by rank."""
    out = Path(out)
    ver = {c["id"]: c for c in json.load(open(out / "verification.json"))["candidates"]} \
        if (out / "verification.json").exists() else {}
    items, seen = [], set()
    tour = out / "photo_tour" / "photo_tour.json"
    if tour.exists():
        for s in json.load(open(tour))["shots"]:
            info = dict(ver.get(s["id"], {}))
            info.update(s)
            photo = out / s["photo"] if s.get("photo") else best_photo(out, s["id"])
            items.append((s["id"], info, photo))
            seen.add(s["id"])
    for cid, c in sorted(ver.items(), key=lambda kv: kv[1].get("rank") or 999):
        if cid in seen or c.get("verdict") not in ("confirmed", "probable", "unconfirmed"):
            continue
        items.append((cid, c, best_photo(out, cid)))
    return items


def load_map(out):
    """The run's saved map as a map source (map_grid.npz: written when the run ends), or None."""
    f = Path(out) / "map_grid.npz"
    if not f.exists():
        return None
    z = np.load(f)
    m = {"free": z["free"], "occupied": z["occupied"], "origin": z["origin"], "res": float(z["res"]),
         "path": z["path"][:, :2] if "path" in z and len(z["path"]) else None, "dog": None}
    return lambda: m


def render_map(m, items, labels, sel, size=380):
    """RGB image of the map (white free, black occupied, grey unknown), the path, the pieces (green: vinyl,
    red: not vinyl, orange: not labelled; the selected one ringed in yellow) and the dog. Returns (img, to_px)."""
    import cv2
    free, occ, org, res = m["free"], m["occupied"], np.asarray(m["origin"], float), m["res"]
    pts = [np.asarray(i[1].get("xyz") or [0, 0])[:2] for i in items]
    if m.get("path") is not None:
        pts += list(np.asarray(m["path"])[:, :2])
    if m.get("dog") is not None:
        pts.append(np.asarray(m["dog"])[:2])
    if not pts:                                   # no path and no pieces: the open floor
        known = np.argwhere(free)
        if not len(known):
            return np.full((size, size, 3), 200, np.uint8), lambda xy: (0, 0)
        pts = [org + known.min(0)[::-1] * res, org + (known.max(0)[::-1] + 1) * res]
    P = np.array(pts)
    lo, hi = P.min(0), P.max(0)                   # zoom to the dog's path and the pieces
    lo, hi = lo - 1.5, hi + 1.5
    span = float(max(hi - lo))
    k = size / span                                              # px per metre
    r0, c0 = np.floor((lo - org) / res).astype(int)[::-1]
    n = int(np.ceil(span / res))
    H, W = free.shape
    img = np.full((n, n, 3), 170, np.uint8)
    rr, cc = np.mgrid[r0:r0 + n, c0:c0 + n]
    ok = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
    sub_free = np.zeros((n, n), bool)
    sub_occ = np.zeros((n, n), bool)
    sub_free[ok] = free[rr[ok], cc[ok]]
    sub_occ[ok] = occ[rr[ok], cc[ok]]
    img[sub_free] = 255
    img[sub_occ] = 0
    img = cv2.resize(img[::-1], (size, size), interpolation=cv2.INTER_NEAREST)

    def to_px(xy):
        return int((xy[0] - lo[0]) * k), int(size - (xy[1] - lo[1]) * k)
    if m.get("path") is not None and len(m["path"]) > 1:
        cv2.polylines(img, [np.array([to_px(p) for p in m["path"]], np.int32)], False, (90, 140, 230), 1, cv2.LINE_AA)
    for j, (cid, info, _) in enumerate(items):
        xy = np.asarray(info.get("xyz") or [0, 0])[:2]
        lab = labels.get(cid, {}).get("vinyl")
        col = (255, 150, 0) if lab is None else ((30, 170, 30) if lab else (220, 40, 40))
        p = to_px(xy)
        if j == sel:
            cv2.circle(img, p, 11, (255, 220, 0), 3, cv2.LINE_AA)
        cv2.circle(img, p, 5, col, -1, cv2.LINE_AA)
        for col_t, th in (((255, 255, 255), 3), ((20, 20, 20), 1)):        # outlined: readable on black walls
            cv2.putText(img, cid, (p[0] + 7, p[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col_t, th, cv2.LINE_AA)
    if m.get("dog") is not None:
        x, y, yaw = m["dog"]
        p = to_px((x, y))
        cv2.circle(img, p, 6, (0, 90, 255), -1, cv2.LINE_AA)
        cv2.line(img, p, (int(p[0] + 14 * np.cos(yaw)), int(p[1] - 14 * np.sin(yaw))), (0, 90, 255), 2)
    cv2.rectangle(img, (2, size - 34), (16 + int(k), size - 2), (255, 255, 255), -1)
    cv2.putText(img, "1 m", (8, size - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (20, 20, 20), 1, cv2.LINE_AA)
    cv2.line(img, (8, size - 24), (8 + int(k), size - 24), (20, 20, 20), 2)
    return img, to_px


def best_photo(out, cid):
    """A mission photo of the candidate: its evidence folder's middle image, or None."""
    d = Path(out) / "evidence" / cid
    fs = sorted(d.glob("*.jpg")) if d.exists() else []
    return fs[len(fs) // 2] if fs else None


class ReviewGUI:
    def __init__(self, out_dir, goto=None, home=None, halt=None, map_source=None):
        """goto(cid, info) -> new photo path or None (the dog walks there); home() -> walks back; halt() stops the
        dog (called after every move, however it ended: done, Stop dog, SPACE / remote, or an error).
        map_source() -> {"free", "occupied", "origin", "res", "path", "dog": (x, y, yaw) or None}: the live map
        (default: the run's map_grid.npz). All optional."""
        import tkinter as tk
        self.out = Path(out_dir)
        self.items = load_items(self.out)
        self.goto, self.home, self.halt = goto, home, halt
        self.map_source = map_source or load_map(out_dir)
        self._map_t = 0.0
        self.stop_flag = False
        self.busy = False
        lf = self.out / "labels.json"
        self.labels = json.load(open(lf)) if lf.exists() else {}
        self.k = 0
        self.root = root = tk.Tk()
        root.title(f"Vinyl review: {self.out.name}")
        root.geometry("1280x780")
        left = tk.Frame(root)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=6, pady=6)
        tk.Label(left, text="Pieces (y / n / g)", font=("Sans", 11, "bold")).pack(anchor="w")
        self.lb = tk.Listbox(left, width=34, height=12, font=("Monospace", 11), exportselection=False)
        self.lb.pack(fill=tk.X)
        tk.Label(left, text="Map (click a piece to select it)", font=("Sans", 11, "bold")).pack(anchor="w",
                                                                                           pady=(8, 0))
        self.map_lbl = tk.Label(left, bg="#aaa", width=380, height=380)
        self.map_lbl.pack()
        self.map_lbl.bind("<Button-1>", self.map_click)
        tk.Label(left, text="green vinyl, red not, orange not labelled; blue: dog", fg="#555").pack(anchor="w")
        self.lb.bind("<<ListboxSelect>>", lambda e: self.select(self.lb.curselection()[0])
                     if self.lb.curselection() else None)
        right = tk.Frame(root)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=6, pady=6)
        self.title = tk.Label(right, text="", font=("Sans", 13, "bold"), anchor="w", justify=tk.LEFT)
        self.title.pack(fill=tk.X)
        self.img = tk.Label(right, bg="black")
        self.img.pack(fill=tk.BOTH, expand=True)
        self.info = tk.Label(right, text="", anchor="w", justify=tk.LEFT, wraplength=900)
        self.info.pack(fill=tk.X)
        bar = tk.Frame(right)
        bar.pack(fill=tk.X, pady=4)
        b = dict(font=("Sans", 12), padx=10, pady=4)
        tk.Button(bar, text="Yes: vinyl (y)", bg="#b6e3b6", command=lambda: self.label(True), **b).pack(side=tk.LEFT)
        tk.Button(bar, text="No: not vinyl (n)", bg="#f0b8b8", command=lambda: self.label(False), **b).pack(
            side=tk.LEFT, padx=6)
        st = tk.NORMAL if goto else tk.DISABLED
        tk.Button(bar, text="Go to it (g)", state=st, command=self.go, **b).pack(side=tk.LEFT, padx=12)
        tk.Button(bar, text="Back to start", state=tk.NORMAL if home else tk.DISABLED, command=self.go_home,
                  **b).pack(side=tk.LEFT)
        tk.Button(bar, text="Stop dog", bg="#ffd27f", state=st, command=self.stop, **b).pack(side=tk.LEFT, padx=6)
        tk.Button(bar, text="Done", command=self.close, **b).pack(side=tk.RIGHT)
        self.status = tk.Label(right, text="" if goto else "(review only: the dog is not connected)", anchor="w",
                               fg="#555")
        self.status.pack(fill=tk.X)
        root.bind("y", lambda e: self.label(True))
        root.bind("n", lambda e: self.label(False))
        root.bind("g", lambda e: self.go() if goto else None)
        root.bind("<Up>", lambda e: self.select(max(self.k - 1, 0)))
        root.bind("<Down>", lambda e: self.select(min(self.k + 1, len(self.items) - 1)))
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.refresh_list()
        if self.items:
            self.select(0)
        else:
            self.title.config(text="No vinyl candidates in this run")

    # ------------------------------------------------------------------ view
    def refresh_list(self):
        self.lb.delete(0, "end")
        for cid, info, _ in self.items:
            lab = self.labels.get(cid, {}).get("vinyl")
            mark = "  ?" if lab is None else (" YES" if lab else "  NO")
            found = "" if info.get("found") is None else (" found" if info["found"] else " not found")
            self.lb.insert("end", f"{mark}  {cid:4s} {info.get('verdict', ''):11s} {info.get('surface', '')}{found}")
            if lab is not None:
                self.lb.itemconfig("end", fg="#1a7f1a" if lab else "#b22222")
        self.lb.selection_clear(0, "end")
        if self.items:
            self.lb.selection_set(self.k)
            self.lb.see(self.k)

    def select(self, k):
        self.k = int(k)
        cid, info, photo = self.items[self.k]
        self.show(photo)
        xyz = info.get("xyz") or [0, 0, 0]
        lab = self.labels.get(cid, {}).get("vinyl")
        self.title.config(text=f"{cid}   {info.get('verdict', '')}   {info.get('surface', '')}   "
                               f"at ({xyz[0]:.2f}, {xyz[1]:.2f}) m   your label: "
                               f"{'not set' if lab is None else ('VINYL' if lab else 'NOT vinyl')}")
        bits = []
        if info.get("similarity") is not None:
            bits.append(f"similarity {info['similarity']}")
        if info.get("distance_m") is not None:
            bits.append(f"photo from {info['distance_m']} m")
        if info.get("found") is False:
            bits.append("NOT found in the tour photo (dashed ring: where it was expected)")
        if info.get("skipped"):
            bits.append(f"tour: {info['skipped']}; mission photo shown")
        if info.get("reason"):
            bits.append(info["reason"])
        self.info.config(text="   |   ".join(bits))
        self.refresh_list()
        self.draw_map()

    def draw_map(self):
        from PIL import Image, ImageTk
        if self.map_source is None:
            self.map_lbl.config(text="no map", image="")
            return
        try:
            img, self._to_px = render_map(self.map_source(), self.items, self.labels, self.k)
        except Exception as e:                              # noqa: BLE001  the photos still work
            self.map_lbl.config(text=f"map failed: {e}", image="")
            return
        self._tk_map = ImageTk.PhotoImage(Image.fromarray(img))
        self.map_lbl.config(image=self._tk_map, width=img.shape[1], height=img.shape[0])

    def map_click(self, ev):
        if not self.items or getattr(self, "_to_px", None) is None:
            return
        d = [np.hypot(*(np.array(self._to_px(np.asarray(i[1].get("xyz") or [0, 0])[:2])) - (ev.x, ev.y)))
             for i in self.items]
        j = int(np.argmin(d))
        if d[j] < 20:
            self.select(j)

    def show(self, photo):
        import cv2
        from PIL import Image, ImageTk
        if photo is None or not Path(photo).exists():
            self.img.config(image="", text="no photo", fg="white")
            return
        im = cv2.imread(str(photo))[..., ::-1]
        W = max(self.img.winfo_width(), 960)
        H = max(self.img.winfo_height(), 540)
        k = min(W / im.shape[1], H / im.shape[0], 1.6)
        im = cv2.resize(im, (int(im.shape[1] * k), int(im.shape[0] * k)), interpolation=cv2.INTER_AREA)
        self._tk = ImageTk.PhotoImage(Image.fromarray(im))
        self.img.config(image=self._tk, text="")

    # ---------------------------------------------------------------- actions
    def label(self, vinyl):
        if not self.items:
            return
        cid, info, photo = self.items[self.k]
        self.labels[cid] = {"vinyl": bool(vinyl), "verdict": info.get("verdict"), "surface": info.get("surface"),
                            "xyz": info.get("xyz"), "photo": None if photo is None else str(Path(photo).relative_to(
                                self.out)) if str(photo).startswith(str(self.out)) else str(photo)}
        json.dump(self.labels, open(self.out / "labels.json", "w"), indent=1)
        self.select(min(self.k + 1, len(self.items) - 1))      # (redraws the map with the new colour)

    def _run(self, what, fn):
        if self.busy:
            return
        self.busy, self.stop_flag = True, False
        self.status.config(text=f"{what} ... (Stop dog / SPACE in the terminal / remote to stop)")
        self.root.update()
        try:
            res = fn()
            self.status.config(text=f"{what}: done")
            return res
        except StopRequested:
            self.status.config(text=f"{what}: stopped")
        except Exception as e:                              # noqa: BLE001  keep the window up
            self.status.config(text=f"{what}: failed ({e})")
        finally:
            self.busy = False
            if self.halt is not None:
                try:
                    self.halt()
                except Exception:                           # noqa: BLE001
                    pass

    def go(self):
        if not self.items or self.goto is None:
            return
        cid, info, _ = self.items[self.k]
        k = self.k
        photo = self._run(f"Walking to {cid}", lambda: self.goto(cid, info))
        if photo:
            self.items[k] = (cid, dict(info, found=info.get("found")), Path(photo))
            self.select(k)

    def go_home(self):
        if self.home is not None:
            self._run("Walking back to the start", self.home)

    def stop(self):
        self.stop_flag = True

    def tick(self, _nav=None):
        """Navigator on_tick hook while the window is open: keep it live (the map follows the dog once a second),
        honour Stop dog."""
        try:
            import time
            if time.monotonic() - self._map_t > 1.0:
                self._map_t = time.monotonic()
                self.draw_map()
            self.root.update()
        except Exception:                                   # noqa: BLE001  window closed
            pass
        if self.stop_flag and self.busy:
            raise StopRequested()

    def close(self):
        json.dump(self.labels, open(self.out / "labels.json", "w"), indent=1)
        self.root.quit()
        self.root.destroy()

    def run(self):
        self.root.mainloop()
        return self.labels
