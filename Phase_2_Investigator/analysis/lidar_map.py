"""3-D LiDAR map of the building: every LiDAR point the dog saw, in 5 cm voxels, with the points of interest.

    lm = LidarMap3D()                       # or LidarMapHook(lm) as a Navigator on_tick
    lm.add(points_world)                    # (N, 3) world-frame points, any number of times
    lm.save(out_dir, pois=..., path_xy=..., truth=...)   # lidar_map.ply, lidar_map.npz, lidar_map_3d.png

Works the same on the real dog (RealGo2Session.points_world: the Go2's voxel map) and in the simulator (the
simulated 3-D LiDAR through the same session). The .ply opens in CloudCompare / MeshLab / Open3D (colours = height);
the .png shows the cloud in 3-D and from above with the points of interest marked.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class LidarMap3D:
    def __init__(self, voxel=0.05, z_range=(-0.1, 3.0)):
        self.voxel, self.z_range = voxel, z_range
        self.counts: dict[int, int] = {}
        self.scans = 0

    _B = 1 << 20                                  # voxel index offset / packing base (covers +-26 km at 5 cm)

    def _pack(self, ijk):
        ijk = ijk + self._B // 2
        return (ijk[:, 0] * self._B + ijk[:, 1]) * self._B + ijk[:, 2]

    def _unpack(self, keys):
        k = np.asarray(keys, np.int64)
        z = k % self._B
        y = (k // self._B) % self._B
        x = k // (self._B * self._B)
        return np.stack([x, y, z], 1) - self._B // 2

    def add(self, pts):
        pts = np.asarray(pts, float).reshape(-1, 3)
        pts = pts[np.isfinite(pts).all(1) & (pts[:, 2] >= self.z_range[0]) & (pts[:, 2] <= self.z_range[1])]
        if not len(pts):
            return
        keys, n = np.unique(self._pack(np.floor(pts / self.voxel).astype(np.int64)), return_counts=True)
        c = self.counts
        for k, m in zip(keys.tolist(), n.tolist()):
            c[k] = c.get(k, 0) + m
        self.scans += 1

    def voxels(self, min_hits=1):
        """(M, 3) voxel centres and (M,) hit counts."""
        if not self.counts:
            return np.zeros((0, 3)), np.zeros(0, int)
        keys = np.fromiter(self.counts.keys(), np.int64, len(self.counts))
        hits = np.fromiter(self.counts.values(), np.int64, len(self.counts))
        ok = hits >= min_hits
        return (self._unpack(keys[ok]) + 0.5) * self.voxel, hits[ok]

    # ------------------------------------------------------------------ output
    @staticmethod
    def _height_rgb(z, lo=0.0, hi=2.6):
        import matplotlib
        t = np.clip((z - lo) / (hi - lo), 0, 1)
        return (matplotlib.colormaps["turbo"](t)[:, :3] * 255).astype(np.uint8)

    def write_ply(self, path, min_hits=1):
        xyz, _ = self.voxels(min_hits)
        rgb = self._height_rgb(xyz[:, 2])
        rec = np.empty(len(xyz), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                        ("red", "u1"), ("green", "u1"), ("blue", "u1")])
        rec["x"], rec["y"], rec["z"] = xyz.T.astype(np.float32)
        rec["red"], rec["green"], rec["blue"] = rgb.T
        with open(path, "wb") as f:
            f.write((f"ply\nformat binary_little_endian 1.0\ncomment crime-dog 3-D LiDAR map, {self.voxel} m voxels\n"
                     f"element vertex {len(rec)}\nproperty float x\nproperty float y\nproperty float z\n"
                     "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode())
            f.write(rec.tobytes())
        return len(rec)

    def save(self, out_dir, pois=(), path_xy=None, truth=(), title="3-D LiDAR map", min_hits=1):
        """lidar_map.ply + lidar_map.npz + lidar_map_3d.png. pois: dicts {xyz, verdict, id}; truth: dicts
        {xyz, id} (simulator ground truth, drawn as open circles)."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        n = self.write_ply(out / "lidar_map.ply", min_hits)
        xyz, hits = self.voxels(min_hits)
        np.savez_compressed(out / "lidar_map.npz", xyz=xyz.astype(np.float32), hits=hits.astype(np.int32),
                            voxel=self.voxel)
        render(xyz, out / "lidar_map_3d.png", pois=pois, path_xy=path_xy, truth=truth, title=title)
        meta = {"voxels": int(n), "voxel_m": self.voxel, "scans": self.scans,
                "bounds_min": np.round(xyz.min(0), 2).tolist() if n else None,
                "bounds_max": np.round(xyz.max(0), 2).tolist() if n else None}
        json.dump(meta, open(out / "lidar_map.json", "w"), indent=1)
        return meta


VERDICT_STYLE = {"confirmed": ("#1a9850", "*", 260), "probable": ("#fdae61", "*", 200),
                 "unconfirmed": ("#7570b3", "o", 70), "rejected": ("#888888", "x", 60)}


def render(xyz, path, pois=(), path_xy=None, truth=(), title="3-D LiDAR map", max_points=60000):
    """3-D view (walls cut at 1.6 m so the rooms are visible) + top view, points of interest on both."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(0)
    if len(xyz) > max_points:
        xyz = xyz[rng.choice(len(xyz), max_points, replace=False)]
    floor = xyz[:, 2] < 0.04
    body = xyz[(~floor) & (xyz[:, 2] < 1.6)]
    fl = xyz[floor]
    fig = plt.figure(figsize=(17, 7.6))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    if len(fl):
        ax.scatter(fl[:, 0], fl[:, 1], fl[:, 2], s=0.4, c="#cfcfcf", alpha=0.35, linewidths=0)
    if len(body):
        ax.scatter(body[:, 0], body[:, 1], body[:, 2], s=1.2, c=body[:, 2], cmap="turbo", vmin=0, vmax=2.6,
                   alpha=0.55, linewidths=0)
    ax2 = fig.add_subplot(1, 2, 2)
    if len(fl):
        ax2.scatter(fl[:, 0], fl[:, 1], s=0.6, c="#d9d9d9", linewidths=0)
    up = xyz[~floor]
    order = np.argsort(up[:, 2])
    sc = ax2.scatter(up[order, 0], up[order, 1], s=1.0, c=up[order, 2], cmap="turbo", vmin=0, vmax=2.6,
                     linewidths=0)
    fig.colorbar(sc, ax=ax2, fraction=0.03, pad=0.01, label="height (m)")
    if path_xy is not None and len(path_xy):
        p = np.asarray(path_xy)
        ax.plot(p[:, 0], p[:, 1], 0.05, color="k", lw=1.0)
        ax2.plot(p[:, 0], p[:, 1], color="k", lw=1.0, label="dog's path")
    for t in truth:
        x, y, z = t["xyz"]
        ax.scatter([x], [y], [z], s=140, facecolors="none", edgecolors="red", linewidths=1.6)
        ax2.scatter([x], [y], s=150, facecolors="none", edgecolors="red", linewidths=1.6)
    ax2.scatter([], [], s=150, facecolors="none", edgecolors="red", label="red vinyl (truth)") if truth else None
    seen = set()
    for p in pois:
        col, mk, sz = VERDICT_STYLE.get(p.get("verdict"), ("#3182bd", "o", 60))
        x, y, z = p["xyz"]
        ax.scatter([x], [y], [z + 0.02], s=sz, color=col, marker=mk, edgecolors="k", linewidths=0.4,
                   depthshade=False)
        lab = p.get("verdict") if p.get("verdict") not in seen else None
        seen.add(p.get("verdict"))
        ax2.scatter([x], [y], s=sz, color=col, marker=mk, edgecolors="k", linewidths=0.4, label=lab)
        if p.get("id") and p.get("verdict") in ("confirmed", "probable"):
            ax2.annotate(p["id"], (x, y), xytext=(4, 4), textcoords="offset points", fontsize=8)
    lo, hi = xyz.min(0) if len(xyz) else np.zeros(3), xyz.max(0) if len(xyz) else np.ones(3)
    hi = np.maximum(hi, lo + 1.0)                     # never a zero-width axis
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(0, 1.6)
    ax.set_zticks([0, 0.8, 1.6])
    ax.set_box_aspect((hi[0] - lo[0], hi[1] - lo[1], 1.6 * 2.0))     # heights x2 so walls and furniture read
    ax.view_init(elev=42, azim=-58)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("3-D (walls cut at 1.6 m)")
    ax2.set_aspect("equal")
    ax2.set_xlabel("x (m)")
    ax2.set_ylabel("y (m)")
    ax2.set_title("from above")
    ax2.legend(loc="upper left", bbox_to_anchor=(1.12, 1.0), fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


class LidarMapHook:
    """Navigator on_tick: add the session's full-height LiDAR points every `every` s (sim or dog time)."""

    def __init__(self, lmap, every=0.5, max_range=6.0):
        self.lmap, self.every, self.max_range, self.next = lmap, every, max_range, 0.0
        self.path = []

    def __call__(self, nav):
        if nav.sim.time < self.next:
            return
        self.next = nav.sim.time + self.every
        self.path.append(np.asarray(nav.sim.state().position[:2], float).copy())
        try:
            pts = nav.sim.points_world(self.max_range)
        except Exception:                          # noqa: BLE001  a missing scan must not end the mission
            return
        self.lmap.add(pts)
