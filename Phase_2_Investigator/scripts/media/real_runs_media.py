#!/usr/bin/env python3
"""README media for the real-dog runs of one day: a summary table, clean LiDAR maps, a map gallery and a chart.

    python scripts/media/real_runs_media.py            # 2026-12-05 -> docs/media/real_runs/20261205/

Reads only what scripts/real_mission.py wrote (outputs/real_mission/<run>/verification.json, labels.json,
map_grid.npz, photo_tour/photo_tour.json, reconstruction.json) and the run's log (logs/real_mission_<run>.log:
stuck events, distance back at the start). Writes:
  full_runs_summary.json        one row per full run (the numbers the READMEs quote)
  run<N>_lidar_map.png          the run's LiDAR occupancy map, path, start, and its pieces by the user's label
  full_runs_maps.jpg            those maps side by side
  full_runs_chart.png           per run: confirmed pieces the user labelled vinyl / not vinyl, and minutes
"""
import glob
import json
import os
import re
import sys

import numpy as np

DAY = "20261205"
# run number -> folder time (the runs that went to the end; test runs are in labels.md)
FULL = {1: "173043", 2: "175532", 3: "183157", 8: "194835", 9: "203155", 10: "205427", 15: "213803", 16: "215329",
        17: "220636", 18: "221927", 20: "223254", 22: "225554"}


def log_for(t):
    for f in sorted(glob.glob(f"logs/real_mission_{DAY}_*.log")):
        if abs(int(f[-10:-4]) - int(t)) <= 2:
            return open(f, errors="replace").read()
    return ""


def summarise(n, t):
    d = f"outputs/real_mission/{DAY}_{t}"
    cands = json.load(open(d + "/verification.json"))["candidates"]
    conf = [c for c in cands if c["verdict"] == "confirmed"]
    lab = json.load(open(d + "/labels.json")) if os.path.exists(d + "/labels.json") else None
    L = log_for(t)
    srch = re.findall(r"verification: (\d+) candidates from (\d+) sightings", L)
    back = re.findall(r"Back at the start: ([0-9.]+) m", L)
    rec = json.load(open(d + "/reconstruction.json"))
    ex = rec.get("extra", rec)
    row = dict(run=n, folder=f"{DAY}_{t}", minutes=ex.get("minutes"), candidates=int(srch[-1][0]) if srch else None,
               sightings=int(srch[-1][1]) if srch else None, confirmed=len(conf), stuck=L.count("stuck at"),
               back_at_start_m=float(back[-1]) if back else None,
               orange_rejected=sum("orange" in c.get("reason", "") for c in cands))
    if lab:
        ids = {c["id"] for c in conf}
        row.update(labelled=len(lab),
                   confirmed_vinyl=sum(lab.get(i, {}).get("vinyl") is True for i in ids),
                   confirmed_not_vinyl=sum(lab.get(i, {}).get("vinyl") is False for i in ids),
                   vinyl_not_confirmed=sum(x.get("vinyl") is True and k not in ids for k, x in lab.items()))
    if os.path.exists(d + "/map_grid.npz"):
        z = np.load(d + "/map_grid.npz")
        row["free_m2"] = round(float((z["free"] & ~z["occupied"]).sum()) * float(z["res"]) ** 2, 1)
        p = z["path"]
        row["path_m"] = round(float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()), 1) if len(p) > 1 else 0.0
    tp = d + "/photo_tour/photo_tour.json"
    if os.path.exists(tp):
        tj = json.load(open(tp))
        sh = tj.get("shots", [])
        row["photo_tour"] = dict(seconds=tj.get("tour_s"), found=sum(s.get("found") is True for s in sh),
                                 not_found=sum(s.get("found") is False for s in sh),
                                 skipped=sum(bool(s.get("skipped")) for s in sh))
    return row


def lidar_map(n, t, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = f"outputs/real_mission/{DAY}_{t}"
    if not os.path.exists(d + "/map_grid.npz"):
        return None
    z = np.load(d + "/map_grid.npz")
    occ, free, seen = z["occupied"], z["free"], z["seen"]
    ox, oy = z["origin"]
    res = float(z["res"])
    img = np.full(occ.shape + (3,), 0.72)
    img[free] = (1, 1, 1)
    if seen.any():
        img[seen & free] = (0.80, 0.93, 0.80)            # floor the camera has seen
    img[occ] = (0.1, 0.1, 0.1)
    ext = (ox, ox + occ.shape[1] * res, oy, oy + occ.shape[0] * res)
    fig, ax = plt.subplots(figsize=(6, 6), dpi=110)
    ax.imshow(img, origin="lower", extent=ext, interpolation="nearest")
    p = z["path"]
    if len(p):
        ax.plot(p[:, 0], p[:, 1], color="#1f6fd1", lw=0.9, label="path")
        ax.plot(*p[0], marker="^", ms=11, color="#7b2cbf", ls="", label="start")
    cands = json.load(open(d + "/verification.json"))["candidates"]
    lab = json.load(open(d + "/labels.json")) if os.path.exists(d + "/labels.json") else {}
    shown = {"vinyl (user)": "#16a34a", "not vinyl (user)": "#dc2626", "not labelled": "#f59e0b"}
    used = set()
    for c in cands:
        if c["verdict"] != "confirmed":
            continue
        v = lab.get(c["id"], {}).get("vinyl")
        k = "vinyl (user)" if v is True else "not vinyl (user)" if v is False else "not labelled"
        ax.plot(c["xyz"][0], c["xyz"][1], "o", ms=9, mec="k", mew=0.8, color=shown[k],
                label=None if k in used else f"confirmed: {k}")
        used.add(k)
        ax.annotate(c["id"], c["xyz"][:2], xytext=(5, 4), textcoords="offset points", fontsize=8)
    if len(p):
        m = np.r_[p.min(0) - 1.5, p.max(0) + 1.5]
        for c in cands:
            if c["verdict"] == "confirmed":
                m[:2] = np.minimum(m[:2], np.array(c["xyz"][:2]) - 1)
                m[2:] = np.maximum(m[2:], np.array(c["xyz"][:2]) + 1)
        ax.set_xlim(m[0], m[2])
        ax.set_ylim(m[1], m[3])
    ax.set_aspect("equal")
    ax.set_title(f"Run {n}: LiDAR map, path and confirmed pieces", fontsize=10)
    ax.set_xlabel("x (m, odometry)")
    ax.set_ylabel("y (m)")
    ax.legend(fontsize=7, loc="upper right", framealpha=0.85)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def chart(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rs = [r for r in rows if "confirmed_vinyl" in r]
    x = np.arange(len(rs))
    fig, ax = plt.subplots(figsize=(8, 4.0), dpi=110)
    v = [r["confirmed_vinyl"] for r in rs]
    nv = [r["confirmed_not_vinyl"] for r in rs]
    un = [r["confirmed"] - a - b for r, a, b in zip(rs, v, nv)]
    ax.bar(x, v, color="#16a34a", label="confirmed, user: vinyl")
    ax.bar(x, nv, bottom=v, color="#dc2626", label="confirmed, user: not vinyl")
    ax.bar(x, un, bottom=np.add(v, nv), color="#d1d5db", label="confirmed, not labelled")
    ax.set_xticks(x, [f"run {r['run']}" for r in rs])
    ax.set_ylabel("confirmed pieces")
    ax.set_ylim(0, max(r["confirmed"] for r in rs) + 1.5)
    ax2 = ax.twinx()
    ax2.plot(x, [r["minutes"] for r in rs], "o-", color="#1f6fd1", label="whole run (min)")
    ax2.set_ylabel("minutes", color="#1f6fd1")
    ax2.set_ylim(0, max(r["minutes"] for r in rs) * 1.25)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4, frameon=False)
    ax.set_title("Real Go2, 5 Dec 2026: the labelled full runs", fontsize=10)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main():
    dst = f"docs/media/real_runs/{DAY}"
    rows = [summarise(n, t) for n, t in FULL.items()]
    json.dump(rows, open(f"{dst}/full_runs_summary.json", "w"), indent=1)
    maps = []
    for n, t in FULL.items():
        m = lidar_map(n, t, f"{dst}/run{n}_lidar_map.png")
        if m:
            maps.append(m)
    import cv2
    ims = [cv2.resize(cv2.imread(m), (440, 440)) for m in maps]
    while len(ims) % 3:
        ims.append(np.full_like(ims[0], 255))
    cv2.imwrite(f"{dst}/full_runs_maps.jpg", np.vstack([np.hstack(ims[i:i + 3]) for i in range(0, len(ims), 3)]),
                [cv2.IMWRITE_JPEG_QUALITY, 85])
    chart(rows, f"{dst}/full_runs_chart.png")
    for r in rows:
        print(r)
    return 0


if __name__ == "__main__":
    sys.exit(main())
