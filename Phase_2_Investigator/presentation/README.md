# Final presentation: an interactive Python slideshow

The Phase 2 final project, from the simulated crime scene to the real Go2's final run, as a live slideshow in
the style of the Reading 6 and Reading 7 decks (ENG6010 repository): pygame-ce, a 1280 x 720 design canvas
drawn at the screen's native resolution, keys and clicks on every slide.

- **Every number is read from the project's result files** at start-up (`data.py`); the file is named in small
  print on each slide.
- **Videos play inside the slides** (the mission GIFs). **Click a video** (or press V) to open the real MP4 in
  your video player: run 22 at 4x speed, or in real time (R on slide 11), and each building's mission.
  **Y** opens the whole of run 22 on YouTube (<https://youtu.be/3Uly4_MtCnQ>; needs internet) on slides 1, 11 and 14.

## Run it

**Linux** (the lab laptop):
```bash
cd ~/Unitree-Dog-Claude-Dog-/Phase_2_Investigator/presentation
./run_presentation.sh              # first time: makes .venv and installs numpy, pygame-ce, Pillow; then fullscreen
./run_presentation.sh --start 10   # start on slide 10
```

**Windows:** double-click `run_presentation.bat` (same steps, Python 3.12-3.15 via the `py` launcher).

**By hand:** `pip install -r requirements.txt`, then `python interactive_presentation.py` (windowed) or
`python interactive_presentation.py --fullscreen`.

| Key | What it does |
|---|---|
| → / Space / PageDown | next slide |
| ← / PageUp | previous slide |
| F | fullscreen on / off |
| Esc | quit |
| V | open the slide's video (where there is one) |
| Y | run 22 on YouTube (slides 1, 11, 14) |

Each slide lists its own keys in the bar at the bottom.

## The slides (about 12 minutes)

| # | Slide | Interactive |
|---|---|---|
| 1 | **Title**: the final run playing, the headline numbers | click the video |
| 2 | **The project's journey**: Test 1 -> Test 2 -> Stages A, R, C -> the mission -> the real dog | click a step |
| 3 | **How a mission works**: camera and LiDAR -> detector, tracks, map -> decision loop -> 10 cm guard -> verify, photo tour, review, walk back | click a block |
| 4 | **Stage A**: the simulated crime scene, five scenarios | 1-5, M: the dog's map |
| 5 | **Bloodstain analysis**: angle, direction, origin, mechanism | G: switch plot |
| 6 | **Stage R**: the dog's own zone map | G: go-to-zone |
| 7 | **Stage C**: stain detector, keep-out, full missions S1-S5 | 1-3 tabs |
| 8 | **The distilled mission policy** vs the old mission | 1-4 metrics |
| 9 | **Three multi-room buildings**, each mission playing | 1-3, click: MP4, L: 3-D map |
| 10 | **Every full real-dog run**, one change at a time | click a run |
| 11 | **Run 22 on video**, synced to the mission phases, with the sighting -> evidence funnel | click: 4x MP4, R: real time, click the timeline |
| 12 | **Run 22's photo tour**: every piece, its close photo, verdict and the user's label | click a piece, S: photo sheet |
| 13 | **What the real dog taught us** | click a lesson |
| 14 | **Results at a glance** | V: the final run again |

![Slide 1](screenshots/slide_01.png)
![Slide 10](screenshots/slide_10.png)
![Slide 11](screenshots/slide_11.png)
![Slide 12](screenshots/slide_12.png)

`python interactive_presentation.py --screenshots screenshots` re-renders every slide as a PNG (no window needed).

## Files

| File | What |
|---|---|
| `interactive_presentation.py` | entry point: the 14 slides |
| `engine.py` | the rendering engine from Reading 7, plus images, GIF playback and video cards that open the MP4 |
| `data.py` | every number on the slides, read from `docs/media/**`, `evaluation/results/**` |
| `slides_intro.py`, `slides_sim.py`, `slides_mission.py`, `slides_real.py`, `slides_closing.py` | the slides |
| `run_presentation.sh` / `.bat` | one-command start (Linux / Windows) |
| `icons/`, `screenshots/` | icons (from Reading 7) and a PNG of every slide |

The written report is [`../FINAL_REPORT.md`](../FINAL_REPORT.md) ([PDF](../Final_Report.pdf)).
