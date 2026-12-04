"""Mission video for the simulator buildings: a Navigator on_tick hook that writes an MP4.

Layout (1152 x 600): a header with time / path / decision; the left side is a near-overhead view that follows the
dog from above (the buildings have no ceiling); the right side shows the dog's front camera on top and the live
map below it. The map shows the path, the dog, the current goal, the tracked red objects (orange = seen,
green = confirmed by the tracker) and the true vinyl positions (small blue rings).

It only renders, with its own MuJoCo renderers: it never touches the session, the detector or the RNGs, so a run
with --video makes the same decisions as one without.
"""
from pathlib import Path

import cv2
import numpy as np

from navigation.plots import map_image

KIND_TEXT = {"frontier": "exploring", "view": "looking at an unseen surface", "check": "checking a likely piece",
             "stop": "mission done"}


class MissionVideo:
    def __init__(self, sim, path, truth=(), every=0.5, fps=10, title=""):
        import imageio.v2 as imageio
        self.sim, self.path, self.every, self.title = sim, Path(path), every, title
        self.truth = [np.asarray(m, float)[:2] for m in truth]
        self.next, self.frames = 0.0, 0
        self.decision, self.goal, self.n_dec = "starting: one look around", None, 0
        self.w = imageio.get_writer(str(self.path), fps=fps, codec="libx264", quality=7, macro_block_size=8)
        self.stills = {}                    # moments worth a still: name -> frame

    # mission_policy.run_mission(on_decision=...)
    def on_decision(self, rec, opts, g, k):
        self.n_dec += 1
        self.decision = f"decision {self.n_dec}: {KIND_TEXT.get(rec['kind'], rec['kind'])}"
        self.goal = None if rec["goal"] is None else np.asarray(rec["goal"], float)

    def _front(self, w, h):
        T = self.sim.camera_pose()                     # OpenCV convention: z forward
        rgb = self.sim.render_camera(T[:3, 3], T[:3, 2], fovy=58.0, width=w, height=h, depth=False,
                                     frame_id="video")
        return rgb.rgb

    def _map(self, nav, tracker, w, h):
        g = nav.grid
        m = np.ascontiguousarray((map_image(g, nav.coverage) * 255).astype(np.uint8)[::-1])
        s = 3                                              # upsample first so the marks stay sharp
        m = cv2.resize(m, (m.shape[1] * s, m.shape[0] * s), interpolation=cv2.INTER_NEAREST)

        def px(x, y):
            return int((x - g.origin[0]) / g.res * s), int((g.shape[0] - (y - g.origin[1]) / g.res) * s)
        for t in self.truth:
            cv2.circle(m, px(*t), 7, (40, 90, 230), 1, cv2.LINE_AA)
        pts = [px(x, y) for _, x, y, _ in nav.log.path]
        if len(pts) > 1:
            cv2.polylines(m, [np.array(pts, np.int32)], False, (120, 120, 200), 1, cv2.LINE_AA)
        if self.goal is not None:
            cv2.drawMarker(m, px(*self.goal), (160, 0, 160), cv2.MARKER_TILTED_CROSS, 12, 2)
        for t in tracker.tracks:
            if t.frames < 2:
                continue
            col = (0, 160, 0) if t.confirmed else (240, 140, 0)
            cv2.circle(m, px(*t.xy[:2]), 5, col, -1, cv2.LINE_AA)
        st = self.sim.state()
        p0 = px(*st.position[:2])
        cv2.circle(m, p0, 7, (20, 20, 20), -1, cv2.LINE_AA)
        cv2.line(m, p0, (int(p0[0] + 16 * np.cos(st.yaw)), int(p0[1] - 16 * np.sin(st.yaw))), (20, 20, 20), 3)
        # fit the whole map in the panel, keeping its aspect
        k = min(w / m.shape[1], h / m.shape[0])
        m = cv2.resize(m, (max(1, int(m.shape[1] * k)), max(1, int(m.shape[0] * k))), interpolation=cv2.INTER_AREA)
        out = np.full((h, w, 3), 255, np.uint8)
        y0, x0 = (h - m.shape[0]) // 2, (w - m.shape[1]) // 2
        out[y0:y0 + m.shape[0], x0:x0 + m.shape[1]] = m
        return out

    def frame(self, nav, tracker):
        chase = self.sim.render_view(768, 576, distance=7.5, elevation=-85, azimuth=90)   # north up, like the map
        right = np.vstack([self._front(384, 288), self._map(nav, tracker, 384, 288)])
        img = np.hstack([chase, right])
        path = (np.hypot(*np.diff(np.array([(x, y) for _, x, y, _ in nav.log.path]), axis=0).T).sum()
                if len(nav.log.path) > 1 else 0.0)
        n_conf = sum(t.confirmed for t in tracker.tracks)
        txt = (f"{self.title}   t = {nav.sim.time:5.0f} s   path {path:5.1f} m   "
               f"red objects confirmed {n_conf}   {self.decision}")
        hdr = np.zeros((24, img.shape[1], 3), np.uint8)
        cv2.putText(hdr, txt, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
        img = np.vstack([hdr, img])
        cv2.putText(img, "front camera", (776, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, "live map", (776, 24 + 288 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 60), 1,
                    cv2.LINE_AA)
        return img

    def hook(self, tracker):
        def tick(nav):
            if nav.sim.time < self.next:
                return
            self.next = nav.sim.time + self.every
            img = self.frame(nav, tracker)
            self.w.append_data(img)
            self.frames += 1
            if self.frames in (40, 200, 400):
                self.stills[f"t{self.frames // 2:04d}s"] = img
        return tick

    def end_card(self, image_paths, seconds=4.0, fps=10):
        """Hold the mission's result images (map, 3-D LiDAR map) at the end of the video."""
        H, W = 600, 1152
        for p in image_paths:
            im = cv2.imread(str(p))
            if im is None:
                continue
            im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            k = min(W / im.shape[1], H / im.shape[0])
            im = cv2.resize(im, (int(im.shape[1] * k), int(im.shape[0] * k)), interpolation=cv2.INTER_AREA)
            card = np.full((H, W, 3), 255, np.uint8)
            y0, x0 = (H - im.shape[0]) // 2, (W - im.shape[1]) // 2
            card[y0:y0 + im.shape[0], x0:x0 + im.shape[1]] = im
            for _ in range(int(seconds * fps)):
                self.w.append_data(card)

    def close(self):
        self.w.close()
        return self.path
