"""Review window: every vinyl candidate's photo, a yes / no label for each, and "go to it" for the dog.

    python scripts/review_gui.py outputs/real_mission/<run>        # after a run: photos and labels only
    real_mission.py opens it at the end of a run with the dog still connected: "Go to it" walks the dog there,
    turns it to face the piece and takes a new photo.

Pieces listed: the photo tour's (photo_tour/photo_tour.json), then any other confirmed / probable / unconfirmed
candidate (verification.json) with its best photo from the mission (evidence/<id>/). Labels are written to
<run>/labels.json at every click: {"C0": {"vinyl": true, "verdict": ..., "xyz": [...], "photo": ...}, ...}.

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


def best_photo(out, cid):
    """A mission photo of the candidate: its evidence folder's middle image, or None."""
    d = Path(out) / "evidence" / cid
    fs = sorted(d.glob("*.jpg")) if d.exists() else []
    return fs[len(fs) // 2] if fs else None


class ReviewGUI:
    def __init__(self, out_dir, goto=None, home=None, halt=None):
        """goto(cid, info) -> new photo path or None (the dog walks there); home() -> walks back; halt() stops the
        dog (called after every move, however it ended: done, Stop dog, SPACE / remote, or an error). Optional."""
        import tkinter as tk
        self.out = Path(out_dir)
        self.items = load_items(self.out)
        self.goto, self.home, self.halt = goto, home, halt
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
        self.lb = tk.Listbox(left, width=34, font=("Monospace", 11), exportselection=False)
        self.lb.pack(fill=tk.Y, expand=True)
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
        self.select(min(self.k + 1, len(self.items) - 1))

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
        """Navigator on_tick hook while the window is open: keep it live, honour Stop dog."""
        try:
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
