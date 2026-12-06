"""The real-dog camera recorder writes a real-time video from the link's newest frames."""
import time

import numpy as np

from real.camera_recorder import CameraRecorder, shorten, stills


class FakeLink:
    def __init__(self):
        self.t0 = time.monotonic()

    def frame(self):
        seq = int((time.monotonic() - self.t0) * 5)              # a new frame 5 times a second (Wi-Fi video)
        img = np.full((540, 960, 3), (seq * 20) % 255, np.uint8)
        return img, seq


def test_records_real_time_and_shortens(tmp_path):
    import cv2
    phase = "mission"
    rec = CameraRecorder(FakeLink(), tmp_path / "camera.mp4", fps=10, width=320, label=lambda: phase)
    rec.start()
    time.sleep(2.2)
    path = rec.stop()
    assert path and path.stat().st_size > 0 and rec.error is None
    assert 15 <= rec.frames <= 25                                 # ~10 fps whatever the source rate
    cap = cv2.VideoCapture(str(path))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == rec.frames
    short = shorten(path, tmp_path / "short.mp4", speed=2, width=160)
    assert short.stat().st_size > 0
    assert stills(path, tmp_path / "stills", [0.5, 1.0])
