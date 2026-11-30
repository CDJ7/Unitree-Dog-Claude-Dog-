# Data collection plan: the real Go2 in the lab (Phase 2)

**On a lab day, follow [`LAB.md`](LAB.md):** the hands-on, step-by-step walkthrough of every session.

This is the plan for **all the data Phase 2 needs from the real dog**: what to collect, why, how much, in
which session, how to label it, and what to send. [`../LAB_PLAN.md`](../LAB_PLAN.md) is the step-by-step
walkthrough for a session day; this file is the plan for the whole data effort behind it.

**This plan assumes:**
- **Stains are printed paper patterns.** They are non-graphic red prints taped to walls and the floor,
  then removed. No real or fake blood is used.
- **You have regular lab access.** So the data is spread over several days, which gives real variety
  and an honest held-out test day.
- **The dog's own front camera is the only camera.** No extra camera is mounted on the dog.
- **Labelling is done in Roboflow,** with a COCO export for training on the laptop GPU.

> ⛔ **The blood-spatter print rule from `LAB_PLAN.md` still holds.** Don't print any stain pattern until
> LAB_PLAN Part 1 is done and I've sent you the printable kit. Session 0 below needs **no red prints at
> all**: only a black-and-white calibration sheet.

---

## Contents
1. [What the data is for](#1-what-the-data-is-for)
2. [The datasets at a glance](#2-the-datasets-at-a-glance)
3. [Session programme](#3-session-programme)
4. [Tools](#4-tools)
5. [Ground truth: measuring where things are](#5-ground-truth-measuring-where-things-are)
6. [D1: lab map and go-to-zone](#6-d1-lab-map-and-go-to-zone)
7. [D2: camera calibration and resolution](#7-d2-camera-calibration-and-resolution)
8. [D3: stain detector photos](#8-d3-stain-detector-photos)
9. [D4: search-run recordings (held-out test day)](#9-d4-search-run-recordings-held-out-test-day)
10. [D5: stain analysis with the Go2 camera](#10-d5-stain-analysis-with-the-go2-camera)
11. [Labelling in Roboflow](#11-labelling-in-roboflow)
12. [Naming, storage and what to send](#12-naming-storage-and-what-to-send)
13. [Safety and lab etiquette](#13-safety-and-lab-etiquette)
14. [What the software still needs, and when it's built](#14-what-the-software-still-needs-and-when-its-built)
15. [Checklists to print](#15-checklists-to-print)

---

## 1. What the data is for

Everything Phase 2 has done so far runs in simulation, and every number in `REPORT.md` is a
**simulation** result. The real data has to answer four questions, in this order:

| # | Question | Simulation answer so far | What real data answers it |
|---|---|---|---|
| Q-R | Can the dog map the lab itself, tag the zones, and walk to a zone? | 4/4 zone goals, 4/4 go-to-zone, 2/2 after relocalisation | **D1:** LAB_PLAN Part 1 trials + your results sheet |
| Q-C2 | Can it tell stain prints from red objects in the lab, with its own camera? | Precision 0.92 / recall 0.92 (image-only model, simulated scenes) | **D3:** labelled Go2 photos → train and test the detector |
| Q-C3/C4 | Can it put found prints at the right place on its map? | 5/7 clusters in scenario 1, 0/15 distractors flagged | **D4:** recordings of search runs past prints at measured positions |
| Q-C5 | What can the Go2's own camera measure about a stain pattern? | Mechanism 5/5, origin within 0.40–0.68 m, but with a 1920×1080, 40° evidence camera | **D2 + D5:** resolution measurements and close-ups of prints with known angles |

**Two principles from the simulation work shape this plan:**
- **Train on what the robot sees.** Both components that failed in simulation (the detector at 320×240,
  the mechanism classifier on ideal data) only worked once they were trained on data taken *the way the
  mission takes it*. So the detector photos are taken by the dog's camera, from the dog's height, while
  it drives, not with a phone.
- **Split by day, never by frame.** Frames a second apart are near-copies. If they land in both train
  and test, the test score is meaningless. Each lab day goes into **one** split, decided before you
  record it (the Test 2 real-data lesson: hold out a whole session).

---

## 2. The datasets at a glance

| ID | Data | Prints needed? | Dog moves? | Labelling | Used for |
|---|---|---|---|---|---|
| **D1** | Mapping runs, go-to-zone and relocalisation trials, results sheet | **No** | Yes, on its own (LAB_PLAN Part 1) | Your results sheet | Stage R real results |
| **D2** | Calibration photos: a printed checkerboard and a scale card at known distances; camera height and pitch | **No** (black and white only) | No (you place it or drive it with the remote) | None (measured) | Pixel size per distance, floor-plane positions for C3 |
| **D3** | Go2 frames of printed stains, red distractors and empty lab, over ≥ 4 days | Yes | You drive it with the remote | Roboflow polygons | Train / valid / test of the real stain detector |
| **D4** | Recordings of search runs past prints at tape-measured positions, on a **held-out day** | Yes | You drive it with the remote (later: on its own) | The placement sheet (positions), plus Roboflow for test frames | Detector test, evidence-map position error, cluster recall |
| **D5** | Close-ups of prints with known impact angles, at true scale and at a labelled enlarged scale | Yes | You position it with the remote | The kit's ground truth (no drawing) | What the Go2 camera can measure: angle, direction, mechanism |

**Target amounts.** These are targets for planning, not results:

| | Sessions | Frames recorded | Frames labelled |
|---|---|---|---|
| D3 train | 3 days | ~1,500 at 1 frame/s | ~400 (every 3rd–4th frame, see section 11) |
| D3 valid | 1 day | ~500 | ~100 |
| D3/D4 test | 1 day (held out) | ~600 | ~150 |
| D5 | 1–2 days | ~200 close-ups | none (ground truth from the kit) |

---

## 3. Session programme

Regular access means each session can be short (about 1–1.5 h of robot time, one battery) and focused.
**Do the sessions in this order;** each one needs what the previous ones produced.

| Session | Data | What happens | Prints | Battery |
|---|---|---|---|---|
| **0** | D1 + D2 | LAB_PLAN Part 1 (steps 0–7): map, go-to-zone, relocalisation. Then the calibration photos (section 7). Measure the landmarks (section 5). | **None** (B/W calibration sheet only) | 1 full |
| — | | **Send me the Part 1 results.** I generate the print kit from the simulator's spatter physics. | | |
| **1** | D3 train | Layout A: 6–8 prints + 4–6 distractors in 2 zones. Lights normal. Record (section 8). | Kit | 1 |
| **2** | D3 train | Layout B: prints moved to new surfaces and zones. Different lighting (blinds down, half the lights). | Kit | 1 |
| **3** | D3 train | Layout C: prints near distractors, on cluttered surfaces, partly hidden. | Kit | 1 |
| — | | **Label sessions 1–3 in Roboflow, export, send me the link or zip.** I train the first real detector and tell you what it gets wrong. | | |
| **4** | D3 valid | Layout D: a new arrangement. Used only to choose thresholds and models. | Kit | 1 |
| **5** | D4 test | **Held-out test day.** Layout E, never seen in training: every print and distractor measured with the tape. Search-run recordings (section 9). Never upload this day's frames into train or valid. | Kit | 1 |
| **6** | D5 | Close-ups of the analysis sheets: true scale and enlarged scale (section 10). | Analysis sheets | 1 |
| **7+** | D4 (repeat) | When the real-dog search mission is built (section 14): the same held-out layout E, now with the dog searching on its own. | Kit | 1 per run |

**Between sessions:** take every print down (section 13). Write the layout on the placement sheet
*before* you take it down. Photograph each surface with the prints up, using the dog's camera (or a phone
if allowed, for documentation only).

**Variety to spread across sessions 1–4.** Change at least two of these each day:

| Factor | Values to cover |
|---|---|
| Lighting | all lights on; half lights; blinds open (daylight) and closed; one darker corner |
| Surface | painted wall; floor (tile, carpet, whichever the lab has); cabinet or desk side; a shelf at camera height (0.3–0.5 m); a door |
| Background | plain wall; next to posters, cables, chair legs; next to red distractors |
| Distance to the dog | 0.5–1 m, 1–2 m, 2–3 m, and some further than 3 m |
| Viewing angle | straight on, 30°, 60° from the side; floor prints seen from 1–3 m (steep) |
| Occlusion | fully visible; partly behind a chair leg or box |
| Pattern type | impact, cast-off line, drip trail, projected, smear: all five in every layout |

---

## 4. Tools

| Tool | What it does | Dog moves by itself? | Status |
|---|---|---|---|
| `scripts/real_check.py` | Sensor check, floor height, one frame | **No** | Built |
| `scripts/map_zones.py --backend real` | The dog explores and tags zones (D1) | **Yes** | Built |
| `scripts/goto_zone.py --backend real` | Relocalise, then walk to a zone (D1) | **Yes** | Built |
| **`scripts/record_frames.py`** | **Full-resolution camera frames + odometry pose + LiDAR map. You drive with the remote** (D2–D5) | **No** (no SportClient) | **Built (this plan)** |
| Print kit (`*.pdf` + `kit_ground_truth.json`) | True-scale stain sheets, enlarged analysis sheets, calibration sheet | — | **After Part 1** |
| Real-dog search mission | `investigate.py` on the real dog: needs floor-plane positions for a camera without depth | Yes | Planned (section 14) |

**Why a new recorder:** Test 2's `record_real.py` saves 224 px crops for the zone classifier. Stains need
the full-resolution stream. `record_frames.py` saves the frames as they come, with the pose for each:

```bash
python scripts/record_frames.py --set train --notes "session 1, layout A, lights on" 2>&1 | tee logs/rec_s1.log
python scripts/record_frames.py --link sim --seconds 20      # rehearse without the dog
```
- `--every 1.0` saves 1 frame per second (default). Use `--every 0.5` when you drive past prints quickly.
- **Stop:** any key in the terminal, or Ctrl+C. Everything recorded so far is kept.
- **Output:** `outputs/frames/<time>_<set>/`, containing `images/`, `frames.csv` (pose per frame),
  `map.png` and `metadata.json`.

---

## 5. Ground truth: measuring where things are

The evidence map (C3) is scored on **where** the dog puts each print. So every print needs a measured
position, in a frame that can be matched to the dog's map.

**Lab frame (once, in session 0):**
1. Pick an **origin**: a wall corner the LiDAR sees well, for example the corner of lab_1 by the door.
   Mark it on the floor with tape and label it `O`.
2. The **x axis** runs along one wall from `O`, and **y** is perpendicular, into the room. Mark a point
   on the x axis 3 m from `O` (`X3`).
3. Measure **4–6 landmarks** with the tape from `O`: other wall corners, pillar faces, the ends of fixed
   benches. They must be things that don't move and that the LiDAR sees. Write them on the landmark sheet:
   ```
   landmark | description                 | x_m  | y_m
   O        | corner lab_1 / door wall    | 0.00 | 0.00
   X3       | tape on wall, 3 m from O    | 3.00 | 0.00
   L1       | pillar, south-west face     | ____ | ____
   ```
4. Later, I fit the transform between the lab frame and each dog map by matching these landmarks to the
   map's corners. Measuring them once is enough while the walls stay put.

**Each print and distractor (every session with prints):** fill in a row of the **placement sheet** as
you tape it up:
```
session | item_id | kind (print/distractor) | kit pattern | surface (wall/floor/raised) | zone | x_m | y_m | height_m | facing (deg) | notes
5       | P07     | print                   | impact_03   | wall                        | lab_2| 4.12| 0.00| 0.35     | 90           | next to red folder
5       | D02     | distractor              | red mug     | raised (desk)               | lab_2| 4.60| 0.40| 0.74     | -            |
```
- **x_m, y_m:** the sheet's centre mark on the floor plan, from `O`. **height_m:** for wall prints, the
  height of the centre mark above the floor.
- **facing:** which way the printed surface faces (0° along +x, 90° along +y). Floor prints face up:
  write `up`.
- **kit pattern:** every kit sheet has an ID printed in its corner (`impact_03`). That ID links the
  sheet to the kit's ground truth: each stain's impact angle and direction, and the area of origin it
  was generated from.
- **Accuracy goal:** ±2 cm with a tape. That's far better than the dog's map (5 cm cells), so the tape
  isn't the limit.

---

## 6. D1: lab map and go-to-zone

This is exactly [`LAB_PLAN.md`](../LAB_PLAN.md) Part 1, steps 0–7. It's listed here so the data plan is
complete.
- **Collect:**
  - the `outputs/real_check/*`, `outputs/zone_map/real_*` and `outputs/goto/*` folders;
  - `logs/`;
  - the results sheet: per trial, the start zone, the target, whether the dog said it arrived, and
    whether it was really in the target zone.
- **The ground truth for zones is your judgement** ("really in the target zone?"). Also mark the four
  zone boundaries on the lab floor plan once, with the landmark frame of section 5. Then the zone map
  can be scored per cell, as in simulation (0.667 there).
- **Amount:** 1 full map, 8–12 go-to-zone trials on the same boot, and 4–6 trials after a reboot.
- **Repeat later:** a second map on another day tells whether the zone map is stable (the same zones in
  the same places).

---

## 7. D2: camera calibration and resolution

**Why:** every later step depends on numbers the simulation only assumed:
- the real image size and field of view (Phase 2 assumes 1280×720 at about 100°);
- the camera's height and pitch on the body, needed to turn a pixel into a floor position, since the
  Go2's camera has no depth;
- how many pixels a millimetre covers at each distance. This decides what stain analysis is possible
  (section 10).

**What you need:** [`print/calibration_sheets.pdf`](print/calibration_sheets.pdf) (made by
`scripts/make_calibration_sheet.py`): page 1 is a **checkerboard (9×6 inner corners, 25 mm squares, A4)**,
page 2 a **scale card** (100 mm check bar, 1 mm ruler, bar groups and dots of 1–15 mm). Black and white
only, so it can be printed any time. Print at 100 %, check the 100 mm bar, and tape both flat on stiff
card. The step-by-step version of this section is [`LAB.md`](LAB.md) Session 0.

**Procedure** (the dog stands still; you move the card, or position the dog with the remote):
1. Start the recorder: `python scripts/record_frames.py --set calib --every 0.5 --notes "D2 calibration"`.
2. **Checkerboard** (camera model): hold it at 0.5, 1.0, 1.5 and 2.0 m in front of the dog. At each
   distance, take 6–8 positions: centre, four corners of the image, and tilted 30°. That's about 30 frames
   in all. The board must be fully in view and sharp.
3. **Scale card** (resolution): tape it flat on a wall at camera height, straight in front of the dog.
   Record 5 s each at 0.3, 0.5, 0.75, 1.0, 1.5 and 2.0 m, measured with the tape from the camera lens to
   the wall. Then tape it on the floor 0.5, 1.0 and 1.5 m in front of the dog (the steep view of floor
   prints).
4. **Camera height:** measure the height of the lens centre above the floor with the tape, with the dog
   standing. Write it down (Phase 2 assumes about 0.41 m in simulation).
5. **Camera pitch:** place a strip of tape across the floor exactly 1.0 m and 2.0 m in front of the lens.
   Record 5 s. The rows they appear at give the pitch.
6. Write all distances on the session sheet next to the frame numbers.

**What I compute from it:**
- the camera intrinsics (focal length, distortion);
- mm per pixel against distance, which says which stain sizes are resolvable at each distance;
- the floor-plane model for C3 (camera height + pitch);
- the real image size, also in `metadata.json` (`image_size`).

---

## 8. D3: stain detector photos

**Goal:** about 400 labelled training frames, 100 validation and 150 test frames of the real lab, taken
by the dog's camera. On the GPU, RF-DETR-Seg is fine-tuned on the simulator's COCO set plus these
frames, and compared with the CPU random forest (the image-only model).

**Setup for each session (sessions 1–4):**
1. Put up the layout (6–8 prints, 4–6 red distractors) and fill in the placement sheet.
2. **Distractors** are what made colour alone fail in simulation. Use red non-blood objects:
   - a red mug, towel, book, cushion or folder, red tape, a fire-extinguisher sign;
   - put some **right next to** prints;
   - leave existing red things in the lab where they are.
3. Check the dog: battery, `real_check.py` PASS. Lights as planned for the day; write the lighting on
   the session sheet.

**Recording:**
```bash
python scripts/record_frames.py --set train --notes "session 1, layout A, all lights" 2>&1 | tee logs/rec_s1.log
```
Drive with the remote at slow speed (≤ 0.3 m/s). Follow this pattern for **each print**, about 1–2
minutes per print:

| Pass | How | Why |
|---|---|---|
| Approach | Drive straight toward it from 3 m to 0.5 m | The full distance range |
| Side pass | Drive past it at about 1 m, so it crosses the image | Off-centre views and angles |
| Turn | Stand 1.5 m away and turn slowly through 90° | It enters and leaves the frame; motion blur |
| Floor prints | Approach from 2–3 m, then stop 0.5 m short. **Never step on a print** | The steep view; keep-out practice |

**Also record:**
- **3–5 minutes of the lab with no prints in view** (about 20 % of the frames): empty walls, shelves,
  distractors on their own. Negatives teach the detector what not to flag.
- One **slow full turn** at the centre of each zone.

**After the session:**
- Check `metadata.json` (frame count) and look at 10 random frames: sharp? prints visible?
- Copy the session folder off the laptop (section 12).
- Upload it to Roboflow into the split decided in the table of section 3 (section 11).

---

## 9. D4: search-run recordings (held-out test day)

**Goal:** an honest test of the whole chain on a layout the detector has never seen. Measure:
- how many prints the dog finds;
- how many distractors it flags;
- how far from the tape-measured position it puts each print on its map.

This is the real counterpart of the simulated missions (scenario 1: 5/7 clusters, 0/3 distractors).

**Session 5 setup:**
- Layout E: a **new** arrangement of 8–10 prints and 6 distractors in at least 3 zones. Every item
  goes on the placement sheet with tape-measured positions.
- Include 2–3 floor prints in places the dog has to pass (doorway, corridor): the keep-out test.
- Before you put the prints up, check the landmarks of section 5 are still where they were.

**Recording, now (before the real-dog search software exists):**
1. Make a fresh map with no prints up yet, for the session: LAB_PLAN step 4, the same command
   (`map_zones.py --backend real`).
2. Put the prints up.
3. Record **3 search runs** with the remote, each from a different start spot:
   `record_frames.py --set test --notes "session 5, run 2, start lab_1 door"`. Drive the way the mission
   would: through every zone, stopping and turning once in each, not straight at the prints.
4. Write down every floor print you drove over by mistake. In simulation this is the keep-out metric.

These recordings are replayed offline through the detector and the evidence map when the floor-plane
projection is built (section 14). They give cluster recall, distractors flagged and position error,
before the dog searches on its own.

**Later (session 7+):** the same layout E, with the dog searching on its own (`investigate.py --backend
real`, when it exists). Keep layout E on the placement sheet so it can be put up again exactly.

**Never** upload session 5 frames into train or valid. Label about 150 of them in Roboflow as the test
split only.

---

## 10. D5: stain analysis with the Go2 camera

**The honest limit first.** In simulation, the analysis used a 1920×1080, 40° evidence camera. The
Go2's front camera resolves about 2 mm per pixel at 1 m (`REPORT.md` section 8), and typical impact
droplets are 1–5 mm. So at true scale most single droplets are only a few pixels wide even at 0.5 m.
D2 measures the real figure. D5 then finds out what is still possible, in two ways:

**D5a: true-scale analysis sheets.**
- Kit sheets with an impact pattern at true size, each with a known area of origin.
- Tape them on a wall and on the floor.
- Position the dog with the remote at its closest standing spots: 0.5 m from floor prints, 0.5–1.0 m from
  wall prints, straight on and at 30°.
- Record 10 s per spot (`--set analysis --every 0.5`).
- **What it answers:** at which distance do the larger stains (≥ 5 mm) give usable ellipses? Can the
  pattern-level features (spread, density, shape of the cluster) still classify the mechanism without
  per-droplet angles?

**D5b: enlarged-scale sheets, clearly labelled.**
- The same patterns with **every stain 4× larger**, but laid out at the true positions and true impact
  angles and directions.
- Each sheet says **"ANALYSIS SHEET: STAINS ×4 SIZE"** in its header, and `kit_ground_truth.json` records
  the factor.
- Width/length (W/L = sin α) and the tail direction don't depend on size. So these sheets test the
  angle, direction and origin measurement through the real camera, lens and lighting, separately from
  the resolution limit.
- Record exactly as for D5a.
- **Results from D5b are always reported as "enlarged stains", never as true-scale performance.**

**Ground truth:** the kit's JSON (each stain's angle, direction, the origin). No drawing is needed.
Note which sheet is up where (placement sheet), and the distance from the lens to the sheet.

**If the analysis still needs more resolution after D5:** the documented options are
- a higher-resolution camera on the dog;
- a mast for raised surfaces (simulation: scenario 4's bed-top cast-off went from 1/19 to 4/19 clusters
  with a 1 m camera).

Neither is in this plan: you said no extra camera.

---

## 11. Labelling in Roboflow

**Project setup (once):**
1. Roboflow → *Create New Project* → type **Instance Segmentation**, name `go2-lab-stains`.
2. **Classes:** match the simulator's COCO set so both can be trained together. Use `impact`, `castoff`,
   `projected`, `drip`, `transfer`. The kit sheet ID tells you the class, so there's no guessing from the
   image.
3. **Don't label distractors.** In the simulator set they are unlabelled too: the detector learns they
   are background.

**What counts as one annotation:**
- **One polygon per stain region:** all the drops of one pattern that touch or nearly touch (gaps under
  about 1 cm at true size) become one polygon around them. That is how the simulator labels "regions"
  (`training/build_coco_dataset.py`).
- A drip trail with gaps larger than that is several regions.
- A print that is cut by the image edge: label the visible part.
- A print too small or too blurred to see in that frame: **don't label it**, and mark the frame `hard`
  (tag) rather than guessing.
- Use **Smart Polygon** (SAM) and correct it. Stains on a white sheet segment well. Check the polygon
  covers the drops, not the white paper around them.

**Which frames to label:** frames 1 s apart are very similar. Upload every frame of a session, then label:
- every frame where a print is closer than about 1.5 m;
- every 3rd frame otherwise;
- about 1 in 10 negative frames (no prints), left with no annotations. Roboflow keeps them as negatives
  when you mark them *null*.

**Splits:** decide them by session (section 3) **before** uploading. When uploading a session, choose
*Add images to: Train* (or *Valid* or *Test*). **Never** use Roboflow's random "rebalance" split: it
mixes days and leaks near-identical frames into the test set.

**Tags to use:** `s1`…`s5` (session), `lights_full` / `lights_half` / `daylight`, `wall` / `floor` /
`raised`, `hard`. They let me break the test score down later (for example, recall by distance or by
lighting).

**Export:**
- *Generate* a version with **no augmentation**: augmentation is done in training.
- Resize: **none** (keep the original size).
- Export format **COCO Segmentation** (`_annotations.coco.json` per split). This is the same layout as
  `datasets/csi_coco/`, which RF-DETR trains on directly.
- Send me the version number and a read-only API key, or the exported zip.

**Label quality check:** after each session, open 20 random labelled frames at full size and check
- every print in view is labelled;
- no distractor is labelled;
- the polygons are tight.

Re-label rather than leave mistakes: label errors in the test split make every result wrong.

---

## 12. Naming, storage and what to send

**On the laptop:**

| What | Where | In git? |
|---|---|---|
| Recordings | `outputs/frames/<time>_<set>/` (`record_frames.py`) | No (`outputs/` is gitignored) |
| Maps, go-to-zone, checks | `outputs/zone_map/`, `outputs/goto/`, `outputs/real_check/` | No |
| Terminal logs | `logs/<name>.log` (`2>&1 | tee`) | No |
| Sheets (session, placement, landmarks, results) | `real_robot/lab_data/*.csv`: `sessions.csv`, `placements.csv`, `landmarks.csv`, `goto_trials.csv` (empty templates with the headers are already there) | **Yes**, commit them (they are ground truth, not data) |

**Session sheet** (`real_robot/lab_data/sessions.csv`), one row per recording:
```
date | session | recording folder | set (train/valid/test/calib/analysis) | layout | lighting | battery % start/end | operator | notes
```

**Backups:** at the end of every session, copy `outputs/frames/` and `outputs/zone_map/` to a USB drive
or cloud storage. A session is about 1–2 GB of JPEGs.

**What to send me after each session:**
- `outputs/frames/*/metadata.json`, `frames.csv` and `map.png` (small);
- 10–20 sample frames;
- the sheets;
- `logs/`;
- after labelling: the Roboflow version (or the COCO export zip).

Push the sheets to the branch, or zip everything. The full image folders stay on your drive and in
Roboflow.

---

## 13. Safety and lab etiquette

- **Supervise every run** and hold the remote. The recorder never moves the dog: you do, with the
  remote. `map_zones.py` and `goto_zone.py` do move it; follow LAB_PLAN's rules for those.
- **Never drive over a floor print on purpose.** Write down any you crossed by mistake: it's data.
- **Tape:** use painter's tape or removable poster putty on walls; never anything that marks paint.
  Floor prints are taped on all four edges so the dog's feet can't catch them.
- **Take everything down** at the end of each session, and leave a note on the door while prints are
  up: "Robot test, printed red patterns are paper props, not real". The prints are non-graphic, but
  people walking in shouldn't be startled.
- **People in frames:** record when the lab is quiet. If people walk through, it's fine to keep the
  frames for the detector, but don't upload faces to Roboflow. Delete those frames or blur them first.
- Never press X then Y (damp) while the dog stands: it collapses.

---

## 14. What the software still needs, and when it's built

Collecting the data doesn't wait for these. The recordings are replayed when each piece is ready.

| Piece | Needs data | Built when |
|---|---|---|
| Camera intrinsics, floor-plane projection for a camera without depth (C3 real) | D2 | After session 0 |
| Print kit generator (true-scale sheets, ×4 analysis sheets, calibration sheet, `kit_ground_truth.json`) | D1 done | After LAB_PLAN Part 1 |
| RF-DETR-Seg fine-tune on the laptop GPU (sim COCO + real frames); compare with the random forest | D3 train/valid | After sessions 1–3 are labelled |
| Offline replay: recordings → detector → evidence map → scored against the placement sheet | D4 recordings + D2 | After session 5 |
| `investigate.py --backend real`: the search on the real dog | All of the above | After the replay works |
| Close-up measurement on Go2 frames | D2 + D5 | After session 6 |

---

## 15. Checklists to print

**Before every session**
- [ ] Battery full; remote charged
- [ ] `nmcli con up go2-direct`, then `ping 192.168.123.161`
- [ ] `python scripts/real_check.py` PASS (sensors only)
- [ ] The session's split decided (train / valid / test) and written on the sheet
- [ ] Placement sheet filled in for every print and distractor (positions from `O`)
- [ ] Lighting set and written down
- [ ] Door note up

**During**
- [ ] Recorder running with `--set` and `--notes`, and `tee` to `logs/`
- [ ] Each print: approach, side pass, turn (floor: stop 0.5 m short)
- [ ] 3–5 min of negatives
- [ ] Floor prints crossed by mistake written down

**After**
- [ ] 10 random frames checked
- [ ] Recordings backed up off the laptop
- [ ] Prints and tape removed; layout kept on the sheet
- [ ] Session row added to `sessions.csv`
- [ ] Uploaded to Roboflow into the right split
- [ ] Sheets and the small files sent / pushed
