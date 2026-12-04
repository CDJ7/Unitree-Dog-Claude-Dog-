#!/usr/bin/env python3
"""mission.mp4 -> README GIF (2 s of sim per frame, 576 px wide) + a 2x2 sheet of stills.

    python scripts/media/video_to_readme.py outputs/buildings/s7_office_vinyl/mission.mp4 out.gif out_stills.jpg
"""
import sys, imageio.v2 as io, numpy as np, cv2
src, gif, sheet = sys.argv[1:4]
r = io.get_reader(src); n = r.count_frames()
end = n - 80                                  # mission frames (end card = 2 x 40)
idx = list(range(0, end, 4))                  # 2 s of sim per GIF frame
frames = [cv2.resize(r.get_data(i), (576, 300), interpolation=cv2.INTER_AREA) for i in idx]
io.mimsave(gif, frames, duration=0.1, loop=0)
pick = [int(end * f) for f in (0.08, 0.35, 0.65, 0.97)]
ims = [r.get_data(i) for i in pick]
s = np.vstack([np.hstack(ims[:2]), np.hstack(ims[2:])])
s = cv2.resize(s, (s.shape[1] // 2 * 1, s.shape[0] // 2 * 1), interpolation=cv2.INTER_AREA)
cv2.imwrite(sheet, cv2.cvtColor(s, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
print(n, len(frames), pick)
