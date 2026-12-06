"""Record the dog's front camera during a real-dog run (scripts/real_mission.py, on by default).

    rec = CameraRecorder(link, out / "camera.mp4", label=lambda: phase)
    rec.start() ... rec.stop()            # camera.mp4: real time, 10 fps, the phase and run time burnt in

A background thread reads the newest WebRTC frame (link.frame(): the same frames the detector gets) every 1/fps s
and writes it, so the video runs at real time whatever the mission loop is doing; a frame that has not changed is
written again (the Wi-Fi video drops frames). Encoding is OpenCV's own MPEG-4 writer, inside the process: starting
an ffmpeg subprocess from the mission (imageio-ffmpeg) hung on the dog (2026-12-05, run 21: fork from a
multi-threaded process, the child never reached exec). shorten() makes the H.264 copies afterwards, from a shell.

    shorten(src, dst, speed=4, width=640)  # a smaller, faster copy for docs/media (git)
"""
from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

import numpy as np

log = logging.getLogger("camera_recorder")


class CameraRecorder(threading.Thread):
    def __init__(self, link, path, fps=10, width=960, label=None):
        super().__init__(daemon=True)
        self.link, self.path, self.fps, self.width = link, Path(path), fps, width
        self.label = label or (lambda: "")
        self.frames = self.new_frames = 0
        self._halt = threading.Event()
        self.t0 = None
        self.error = None

    def run(self):
        import cv2
        w = None
        last, last_seq = None, None
        self.t0 = time.monotonic()
        try:
            while not self._halt.is_set():
                t_next = self.t0 + (self.frames + 1) / self.fps
                try:
                    img, seq = self.link.frame()
                except Exception:                                  # noqa: BLE001  no frame yet
                    img, seq = None, None
                if img is not None and seq != last_seq:
                    h = int(round(img.shape[0] * self.width / img.shape[1] / 2)) * 2
                    last, last_seq = cv2.resize(img, (self.width, h)), seq
                    self.new_frames += 1
                if last is not None:
                    if w is None:
                        w = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps,
                                            (last.shape[1], last.shape[0]))
                    f = last.copy()
                    s = time.monotonic() - self.t0
                    text = f"{int(s // 60)}:{s % 60:04.1f}  {self.label()}"
                    cv2.rectangle(f, (0, 0), (f.shape[1], 30), (0, 0, 0), -1)
                    cv2.putText(f, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
                    w.write(f)
                    self.frames += 1
                self._halt.wait(max(0.0, t_next - time.monotonic()))
        except Exception as e:                                         # noqa: BLE001  never end a run over video
            self.error = e
            log.warning("camera recording stopped: %s", e)
        finally:
            if w is not None:
                w.release()

    def stop(self):
        """Finish the file (safe to call twice; also registered with atexit by the mission)."""
        if self._halt.is_set() and not self.is_alive():
            return self.path if self.path.exists() else None
        self._halt.set()
        self.join(timeout=10)
        s = time.monotonic() - (self.t0 or time.monotonic())
        log.info("Camera video: %s (%d frames, %d new from the dog, %.0f s)", self.path, self.frames,
                 self.new_frames, s)
        return self.path if self.path.exists() else None


def shorten(src, dst, speed=4, width=640, crf=30):
    """A copy of src `speed` times faster, `width` px wide, for docs/media. Returns dst."""
    import subprocess

    import imageio_ffmpeg
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([exe, "-y", "-loglevel", "error", "-i", str(src), "-an", "-threads", "2",
                    "-vf", f"setpts=PTS/{speed},scale={width}:-2", "-r", "10", "-c:v", "libx264", "-crf", str(crf),
                    "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)], check=True)
    return Path(dst)


def stills(src, dst_dir, times_s, width=960):
    """JPEG stills from src at the given times (s): for the READMEs."""
    import cv2
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 10
    out = []
    Path(dst_dir).mkdir(parents=True, exist_ok=True)
    for t in times_s:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, f = cap.read()
        if not ok:
            continue
        f = cv2.resize(f, (width, int(f.shape[0] * width / f.shape[1])))
        p = Path(dst_dir) / f"still_{int(t):04d}s.jpg"
        cv2.imwrite(str(p), f, [cv2.IMWRITE_JPEG_QUALITY, 88])
        out.append(p)
    return out
