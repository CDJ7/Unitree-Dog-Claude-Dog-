"""Points of interest in camera frames: blood-like stains (colour blobs) and objects (YOLO-World, GPU).

No bloodstain-pattern analysis: a stain is "a red / dark-red mark this big, on this surface", which a
low-quality camera can still deliver. Objects come from an open-vocabulary YOLO-World model, so the
vocabulary (weapons, personal items, ...) is a list of words in POIDetectorConfig, not a retrained model.
Red objects (cushion, mug, towel...) found by YOLO are not counted as stains.

Each detection is placed in the world with the frame's depth (sim) - on the real dog the depth comes from
LiDAR points projected into the image (go2_stream/perception/depth_fusion.py) - and fed to a POIMap.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import cv2
import numpy as np

log = logging.getLogger("poi_detector")

DEFAULT_OBJECTS = ["knife", "baseball bat", "hammer", "metal pipe", "scissors", "bottle", "wine glass",
                   "cell phone", "wallet", "handbag", "backpack", "shoe", "glove", "hat", "keys", "rope",
                   "cushion", "mug", "towel", "book", "chair", "person", "mannequin"]


@dataclass
class POIDetectorConfig:
    # stains (HSV, OpenCV ranges: H 0-180, S/V 0-255). Red wraps around H=0. Measured on the sim (scene 5,
    # 320x240): stain pixels H <= 12, S >= 35; cream wall H ~23; brown floor H 15-19. Spatter droplets are
    # single faint pixels at 2 m, so pixels are kept individually and nearby ones merged into a region.
    hue_max_low: int = 12              # red: H <= this ...
    hue_min_high: int = 160            # ... or H >= this
    sat_min: int = 35
    val_min: int = 30                  # very dark pixels are shadows, not stains
    val_max: int = 250
    # Vivid, bright red is dyed fabric / plastic (sim distractors: cushion S 235 V 191, book S 239 V 158, mug S 230
    # V 204), not a stain (sim stain pixels S 35-140). Real fresh blood can be fairly vivid: re-measure on the dog.
    vivid_sat_min: int = 190
    vivid_val_min: int = 120
    max_vivid_px: int = 8              # a region with this many vivid-red pixels is a red object, dropped whole
    # A stain is a LOCAL colour difference: a pixel must be this much more saturated than the median of its
    # bg_px neighbourhood (house 185's pale pink brick wall passed a fixed threshold everywhere).
    sat_contrast: int = 22
    bg_px: int = 21
    max_region_frac: float = 0.15      # a "stain" covering more of the image than this is a surface, not a stain
    merge_px: int = 6                  # stain pixels this close (dilation radius) form one region
    min_dot_px: int = 4                # a region needs this many stain pixels (one stray pixel is noise)
    max_depth_m: float = 4.0           # stains further than this are not localised reliably
    stain_surfaces: tuple | None = None  # keep only stains on these surfaces (e.g. ("floor",)); None = all
    # per surface: a stain's pixels must have at least this mean saturation (e.g. {"wall": 110}: red vinyl seen
    # face-on is S ~150, the faint red clutter on lab cabinets S 50-70; floor vinyl at 2 m is glare-washed, S ~45)
    min_mean_sat: dict | None = None
    floor_max_z: float = 0.15          # horizontal surface below this height = floor
    # Learned stain segmentation (perception/stain_net.py, trained on sim views on the GPU). When the file exists
    # it replaces the colour rules above; None or a missing file = colour rules. Sim-trained: on the real dog,
    # compare it with the colour rules (stain_model=None) before relying on it.
    stain_model: str | None = "weights/stain_unet.pt"
    # objects
    use_objects: bool = True
    object_model: str = "weights/yolov8s-worldv2.pt"   # relative to Phase_2_Investigator; downloaded if missing
    object_classes: list = field(default_factory=lambda: list(DEFAULT_OBJECTS))
    object_conf: float = 0.25
    imgsz: int = 640
    not_stain_labels: tuple = ("cushion", "mug", "towel", "book", "chair", "handbag", "backpack", "bottle")
    # Room structure, not evidence: detected so the map can tell windows from walls (navigation/windows.py),
    # never added to the POI map.
    structure_classes: tuple = ("window", "glass door")


@dataclass
class StainBlob:
    bbox: tuple                        # x, y, w, h (pixels)
    area_px: int
    xyz: np.ndarray | None = None      # world
    normal: np.ndarray | None = None   # world, pointing towards the camera
    surface: str = "unknown"
    area_cm2: float = 0.0
    region: int = 0                    # id in the label image returned by stains()
    hue: float | None = None           # median hue of its pixels, OpenCV units, wrapped: red ~0, orange ~10
    sat: float | None = None           # median saturation of its pixels
    fill: float | None = None          # its pixels / its tightest rotated rectangle: ~0.8+ for a square piece


@dataclass
class ObjectDet:
    label: str
    conf: float
    bbox: tuple                        # x1, y1, x2, y2
    xyz: np.ndarray | None = None


class POIDetector:
    def __init__(self, cfg: POIDetectorConfig | None = None, device: str | None = None):
        self.cfg = cfg or POIDetectorConfig()
        self.yolo = None
        self.device = device
        self.seg = None
        if self.cfg.use_objects:
            self._load_yolo()
        if self.cfg.stain_model:
            from pathlib import Path
            path = Path(self.cfg.stain_model)
            if not path.is_absolute():
                path = Path(__file__).resolve().parents[1] / path
            if path.exists():
                if self.device is None:
                    import sys
                    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
                    from gpu import setup_gpu
                    self.device = setup_gpu()
                from perception.stain_net import StainSegmenter
                self.seg = StainSegmenter(path, self.device)
                log.info("Stain segmentation network %s (threshold %.2f)", path.name, self.seg.threshold)
            else:
                log.info("No stain network at %s: colour rules", path)

    def _load_yolo(self):
        from ultralytics import YOLOWorld
        if self.device is None:
            import sys
            from pathlib import Path
            sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
            from gpu import setup_gpu
            self.device = setup_gpu()
        from pathlib import Path
        path = Path(self.cfg.object_model)
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[1] / path
        if not path.exists():                              # first run: ultralytics downloads it, then keep it here
            import shutil
            YOLOWorld(path.name)
            path.parent.mkdir(parents=True, exist_ok=True)
            if Path(path.name).exists():
                shutil.move(path.name, path)
        self.yolo = YOLOWorld(str(path) if path.exists() else path.name)
        self.yolo.set_classes(list(self.cfg.object_classes) + [c for c in self.cfg.structure_classes
                                                               if c not in self.cfg.object_classes])
        log.info("YOLO-World %s on %s, %d classes + structure %s", self.cfg.object_model, self.device,
                 len(self.cfg.object_classes), list(self.cfg.structure_classes))

    # ------------------------------------------------------------------ stains
    def stain_mask(self, rgb):
        c = self.cfg
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        s_bg = cv2.medianBlur(s, c.bg_px)
        red = ((h <= c.hue_max_low) | (h >= c.hue_min_high)) & (s >= c.sat_min) & (v >= c.val_min) & (v <= c.val_max)
        red &= s.astype(np.int16) - s_bg.astype(np.int16) >= c.sat_contrast
        vivid = red & (s >= c.vivid_sat_min) & (v >= c.vivid_val_min)
        return (red & ~vivid).astype(np.uint8), vivid.astype(np.uint8)

    def stains(self, rgb):
        """Stain regions: stain pixels merged with their neighbours within merge_px. Returns (blobs, labels)
        where labels marks only the stain pixels themselves with their region id. A region touching vivid red
        (a dyed object: its shaded side and edges look like stain) is dropped as a whole."""
        if self.seg is not None:                          # learned: no vivid-object rule needed
            dots, vivid = self.seg.mask(rgb), np.zeros(rgb.shape[:2], np.uint8)
        else:
            dots, vivid = self.stain_mask(rgb)
        k = np.ones((2 * self.cfg.merge_px + 1,) * 2, np.uint8)
        n, regions, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(dots | vivid, k), connectivity=8)
        lab = regions * dots
        counts = np.bincount(lab.ravel(), minlength=n)
        vivid_counts = np.bincount((regions * vivid).ravel(), minlength=n)
        out = []
        for i in range(1, n):
            too_big = stats[i][4] > self.cfg.max_region_frac * dots.size
            if counts[i] >= self.cfg.min_dot_px and vivid_counts[i] < self.cfg.max_vivid_px and not too_big:
                x, y, w, h, _ = stats[i]
                out.append(StainBlob((int(x), int(y), int(w), int(h)), int(counts[i]), region=i))
        return out, lab

    # ------------------------------------------------------------------ objects
    def objects(self, rgb):
        if self.yolo is None:
            return []
        bgr = rgb[..., ::-1]
        r = self.yolo.predict(bgr, conf=self.cfg.object_conf, imgsz=self.cfg.imgsz, device=self.device,
                              quantize=16 if self.device == "cuda" else None, verbose=False)[0]
        out = []
        if r.boxes is not None:
            for xyxy, cf, k in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()):
                out.append(ObjectDet(r.names[int(k)], float(cf), tuple(float(v) for v in xyxy)))
        return out

    # ------------------------------------------------------------------ world placement (sim CameraFrame)
    def detect_frame(self, frame):
        """frame: sim_env.interfaces.CameraFrame (rgb, depth_m, K, T_world_cam). Returns (stains, objects) with xyz."""
        rgb, depth = frame.rgb, frame.depth_m
        objs = self.objects(rgb)
        for o in objs:
            x1, y1, x2, y2 = (int(round(v)) for v in o.bbox)
            o.xyz = self._world_of_region(frame, slice(max(y1, 0), max(y2, y1 + 1)), slice(max(x1, 0), max(x2, x1 + 1)))
        blobs, lab = self.stains(rgb)
        keep, sat, hue = [], None, None
        for b in blobs:
            x, y, w, h = b.bbox
            cx, cy = x + w / 2, y + h / 2
            if any(o.label in self.cfg.not_stain_labels and o.bbox[0] <= cx <= o.bbox[2] and o.bbox[1] <= cy <= o.bbox[3]
                   for o in objs):
                continue                                  # a red object, not a stain
            ys, xs = np.nonzero(lab[y:y + h, x:x + w] == b.region)
            ys, xs = ys + y, xs + x
            d = depth[ys, xs]
            ok = np.isfinite(d) & (d > 0.05) & (d < self.cfg.max_depth_m)
            if ok.sum() < 3:
                continue
            pts = frame.backproject(xs[ok], ys[ok], d[ok])
            b.xyz = np.median(pts, axis=0)
            b.normal = self._normal(frame, int(cx), int(cy))
            b.surface = self._surface(b.xyz, b.normal)
            if self.cfg.stain_surfaces is not None and b.surface not in self.cfg.stain_surfaces:
                continue
            need = (self.cfg.min_mean_sat or {}).get(b.surface)
            if need is not None:
                if sat is None:
                    sat = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 1]
                if float(sat[ys, xs].mean()) < need:
                    continue
            dm = float(np.median(d[ok]))
            b.area_cm2 = b.area_px * dm * dm / (frame.K[0, 0] * frame.K[1, 1]) * 1e4
            if hue is None:
                hue = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 0].astype(np.int16)
            hh = hue[ys, xs]
            b.hue = float(np.median(np.where(hh >= 90, hh - 180, hh)))
            if sat is None:
                sat = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 1]
            b.sat = float(np.median(sat[ys, xs]))
            (_, _), (rw, rh), _ = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))
            b.fill = float(min(1.0, len(xs) / max((rw + 1) * (rh + 1), 1.0)))
            keep.append(b)
        return keep, objs

    def _world_of_region(self, frame, ys, xs):
        d = frame.depth_m[ys, xs]
        ok = np.isfinite(d) & (d > 0.05) & (d < 8.0)
        if ok.sum() < 3:
            return None
        vv, uu = np.nonzero(ok)
        dd = d[ok]
        near = dd <= np.percentile(dd, 50)                 # the object, not the wall behind it
        return np.median(frame.backproject(uu[near] + xs.start, vv[near] + ys.start, dd[near]), axis=0)

    @staticmethod
    def _normal(frame, u, v, r=3):
        H, W = frame.depth_m.shape
        u0, u1 = max(u - r, 0), min(u + r, W - 1)
        v0, v1 = max(v - r, 0), min(v + r, H - 1)
        d = frame.depth_m
        if not all(np.isfinite(d[q, p]) for q, p in ((v, u0), (v, u1), (v0, u), (v1, u))):
            return None
        a = frame.backproject(u1, v) - frame.backproject(u0, v)
        b = frame.backproject(u, v1) - frame.backproject(u, v0)
        n = np.cross(b, a)
        if np.linalg.norm(n) < 1e-9:
            return None
        n = n / np.linalg.norm(n)
        cam = frame.T_world_cam[:3, 3]
        if np.dot(n, cam - frame.backproject(u, v)) < 0:   # point it towards the camera (into the room)
            n = -n
        return n

    def _surface(self, xyz, normal):
        if normal is None:
            return "unknown"
        if abs(normal[2]) > 0.8:                           # horizontal
            return "floor" if xyz[2] <= self.cfg.floor_max_z else "furniture"
        if abs(normal[2]) < 0.35:
            return "wall"
        return "furniture"

    def add_to_map(self, pmap, stains, objects):
        for b in stains:
            if b.xyz is not None:
                pmap.add("stain", "stain", b.xyz, b.surface, b.normal, size=b.area_cm2)
        for o in objects:
            if o.xyz is not None and o.label not in self.cfg.structure_classes:
                pmap.add("object", o.label, o.xyz, conf=o.conf)

    def structure(self, objects):
        """The window / glass-door detections among `objects` (room structure, not POIs)."""
        return [o for o in objects if o.label in self.cfg.structure_classes]
