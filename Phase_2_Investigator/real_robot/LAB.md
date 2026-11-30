# LAB.md: collecting data with the real Go2, step by step

This is the **hands-on walkthrough** for a data-collection day in the lab: what to bring, what to type,
what to write down, and what to send. The reasons behind each step (why it's split by day, how much is
enough, how to label) are in [`DATA_COLLECTION.md`](DATA_COLLECTION.md); you don't need to read it to
follow this.

**Golden rules:**
1. **Nothing in this file makes the dog move by itself, except Session 0 step 0.7** (`map_zones` /
   `goto_zone`, which [`../LAB_PLAN.md`](../LAB_PLAN.md) covers). Everywhere else **you** drive with the
   Unitree remote, and the laptop only records.
2. **Every recording gets `--set` and `--notes`,** and every command is piped into `logs/`.
3. **Write things down as you go,** in the sheets in `real_robot/lab_data/`. The sheets are the ground
   truth; without them the photos can't be scored.
4. **Never drive over a floor print.** If you do by accident, write it down.

| Session | What | Red prints? | Ready now? |
|---|---|---|---|
| **0** | Landmarks, camera calibration, LAB_PLAN Part 1 (map + go-to-zone) | **No** (black-and-white calibration sheets only) | **Yes: start here** |
| 1–3 | Stain detector training photos | Yes (the kit) | After Session 0 is sent and the kit arrives |
| 4 | Validation photos | Yes | After 1–3 |
| 5 | Held-out test day: search runs | Yes | After 4 |
| 6 | Close-ups for analysis | Yes (analysis sheets) | After 5 |

---

## Before every session (10 minutes)

**Bring:**
- the dog, a full battery, and the charged remote;
- the laptop and the Ethernet cable;
- a tape measure (5 m or longer), painter's tape, a marker;
- stiff card to tape the printed sheets to (cardboard or a clipboard);
- (sessions 1+) the printed kit and the red distractor objects.

**In a terminal on the laptop:**
```bash
source ~/go2venv/bin/activate
cd ~/Unitree-Dog-Claude-Dog- && git pull                    # the latest code and sheets
cd Phase_2_Investigator && mkdir -p logs
```

**Connect the dog** (Ethernet, as in LAB_PLAN step 1):
```bash
nmcli con up go2-direct                                      # first time ever: ../go2_stream/setup_network.sh nmcli <iface>
ping -c 3 192.168.123.161                                    # the dog must answer
python scripts/real_check.py --seconds 15 2>&1 | tee logs/check_$(date +%m%d).log
```
`real_check` must say **PASS** on odometry, LiDAR and camera. It never moves the dog. Note the **floor
height** line: if it differs from 0.31 m by more than 0.06 m, add `--body-height <value>` to every
command today.

**Start a row in the session sheet** `real_robot/lab_data/sessions.csv` (open it in any text editor; one
line per recording, comma-separated):
```
date,session,recording_folder,set,layout,lighting,battery_start,battery_end,operator,notes
2026-12-01,0,(fill in after),calib,-,all lights,100,,<your name>,
```

**How the recorder works** (used in every session):
```bash
python scripts/record_frames.py --set <train|valid|test|calib|analysis> --notes "<what is happening>" 2>&1 | tee logs/<name>.log
```
- It prints `Recording to outputs/frames/<time>_<set>`. **Copy that folder name into the session sheet.**
- Drive with the **remote**. The laptop sends no motion commands.
- It saves 1 frame per second (`--every 0.5` for 2 per second) and prints a count every 10 frames.
- **Stop:** press any key in the terminal (or Ctrl+C). Everything up to then is saved.
- `--seconds 6` stops by itself after 6 s (used for calibration shots).

---

## Session 0: landmarks, calibration and the lab map (no red prints)

**Time:** about 2 hours (one battery for step 0.7). **Print first:**
[`print/calibration_sheets.pdf`](print/calibration_sheets.pdf), 2 pages, A4 landscape, black and white.
- Print at **100 % / "Actual size"**. Turn off "Fit to page".
- Check with a ruler: on page 2 the top black bar must be **100 mm**, and on page 1 **10 squares = 250 mm**.
  If not, reprint at the right scale.
- Tape each page **flat** on stiff card. A bent checkerboard spoils the calibration.

### 0.1 Mark the lab frame (15 min, once)
1. Pick an origin: a **wall corner the LiDAR can see**, for example the corner of lab_1 by the door. Put
   a tape cross on the floor there and write `O` on it.
2. Pick the x-axis: along one straight wall from `O`. Put a tape mark on the floor along that wall,
   exactly **3.00 m** from `O`, labelled `X3`. y points into the room.
3. Measure 4–6 more **landmarks** that never move and that the LiDAR sees: other wall corners, pillar
   faces, ends of fixed benches. For each, measure x (along the wall from `O`) and y (straight out from
   the wall).
4. Fill in `real_robot/lab_data/landmarks.csv`:
   ```
   landmark,description,x_m,y_m
   O,corner lab_1 / door wall,0.00,0.00
   X3,tape on wall 3 m from O,3.00,0.00
   L1,pillar south-west face,4.85,2.10
   ```
5. Take a phone photo of a rough sketch of the lab with `O`, the axes and the landmarks. Save it as
   `real_robot/lab_data/lab_sketch.jpg`.

### 0.2 Measure the camera (5 min)
With the dog **standing**, measure with the tape and write in the `notes` of the session sheet:
- the **height of the camera lens centre** above the floor (simulation assumes about 0.41 m);
- the **distance from the lens to the front of the dog's nose / body**.

### 0.3 Camera pitch (5 min)
1. Stand the dog in open floor. Put a strip of tape across the floor **exactly 1.00 m** in front of the
   lens, and another at **2.00 m**.
2. Record:
   ```bash
   python scripts/record_frames.py --set calib --seconds 6 --notes "pitch: tape at 1.00 and 2.00 m" 2>&1 | tee logs/calib_pitch.log
   ```

### 0.4 Checkerboard (15 min): page 1, `CAL-CHECKER`
The dog stands still. **You hold the board**, squarely facing the camera. Do one recording per distance:
```bash
python scripts/record_frames.py --set calib --every 0.5 --seconds 20 --notes "checker 0.5 m" 2>&1 | tee logs/calib_checker_050.log
python scripts/record_frames.py --set calib --every 0.5 --seconds 20 --notes "checker 1.0 m" 2>&1 | tee logs/calib_checker_100.log
python scripts/record_frames.py --set calib --every 0.5 --seconds 20 --notes "checker 1.5 m" 2>&1 | tee logs/calib_checker_150.log
python scripts/record_frames.py --set calib --every 0.5 --seconds 20 --notes "checker 2.0 m" 2>&1 | tee logs/calib_checker_200.log
```
During each 20 s recording, move the board slowly through these positions, holding each about 2 s:
1. centre of the view;
2. top-left, top-right, bottom-left and bottom-right of the view (the board fully inside the picture);
3. tilted about 30° left, then right, then forward.

The **whole board must be in the picture and sharp**. If the dog's view is hard to judge, look at the
frames afterwards (`outputs/frames/<folder>/images/`) and repeat any distance where the board was cut off.

### 0.5 Scale card on a wall (10 min): page 2, `CAL-SCALE`
1. Tape the card flat on a wall, with its centre at the **camera height** from 0.2.
2. Put the dog straight in front of it, facing it. For each distance, measure **from the lens to the
   wall** with the tape, then record:
   ```bash
   for d in 0.30 0.50 0.75 1.00 1.50 2.00; do
     read -p "Put the lens $d m from the card, then press Enter " _
     python scripts/record_frames.py --set calib --seconds 6 --notes "scale wall $d m" 2>&1 | tee logs/calib_scale_wall_$d.log
   done
   ```
   Move the dog with the remote between distances. The script waits for Enter each time.

### 0.6 Scale card on the floor (5 min)
Tape the card flat on the floor, straight ahead of the dog, with the ruler across the view.
```bash
for d in 0.50 1.00 1.50; do
  read -p "Put the card centre $d m in front of the lens (along the floor), then press Enter " _
  python scripts/record_frames.py --set calib --seconds 6 --notes "scale floor $d m" 2>&1 | tee logs/calib_scale_floor_$d.log
done
```

### 0.7 Map the lab and go-to-zone trials (about 1 hour; **the dog moves on its own**)
Follow **[`../LAB_PLAN.md`](../LAB_PLAN.md) Part 1, steps 3–6** exactly: a short map, the full map, the
go-to-zone trials on the same boot, then the trials after a reboot. Write each trial into
`real_robot/lab_data/goto_trials.csv`:
```
date,trial,step,start_zone,target,dog_said_arrived,really_in_target,notes
2026-12-01,1,5,lab_1,lab_2,Y,Y,
```

### 0.8 Zone boundaries (10 min)
On the sketch from 0.1, draw where lab_1, lab_2, open_area and shelves begin and end, and measure each
boundary's x / y from `O` (2–4 points per boundary). Add them to the sketch photo. This lets me score the
dog's zone map cell by cell, as in simulation.

### 0.9 End of Session 0
Do the [end-of-session steps](#end-of-every-session-15-minutes). Then **tell me Session 0 is done**. I
use the calibration to build the floor-plane positions, and generate the stain-print kit.

---

<br>

# 🟥 STOP. Don't print any stain patterns before this line. 🟥

**Sessions 1–6 need the stain kit, which doesn't exist yet.** I generate it after Session 0 (and LAB_PLAN
Part 1) is done and sent. Each sheet has an ID in its corner (for example `impact_03`), and
`kit_ground_truth.json` gives each stain's angle and direction, and each pattern's origin.

---

## Sessions 1–4: detector photos (one session per day, about 1 hour each)

| Session | Set (`--set`) | Layout | Lighting | Change from the day before |
|---|---|---|---|---|
| 1 | `train` | A: 6–8 prints + 4–6 distractors in 2 zones | all lights | — |
| 2 | `train` | B: prints on new surfaces, in other zones | half lights or blinds down | surfaces, zones, light |
| 3 | `train` | C: prints next to distractors, cluttered, some partly hidden | daylight if possible | clutter, occlusion |
| 4 | **`valid`** | D: a new arrangement | mixed | everything |

**Every layout needs all five pattern types** (impact, cast-off, drip, projected, smear), on walls **and**
the floor, plus distractors (red mug, towel, book, cushion, folder, red tape). Put some distractors
**right next to** prints.

### Step 1: put the layout up and write it down (20 min)
For each print and distractor:
1. Tape it up: painter's tape on all four edges for floor prints. Wall prints at varied heights,
   including some at the camera height and some on low furniture (0.3–0.5 m).
2. Measure its **centre** from `O` (x, y) and its height above the floor.
3. Add a row to `real_robot/lab_data/placements.csv`:
   ```
   session,item_id,kind,kit_pattern,surface,zone,x_m,y_m,height_m,facing_deg,notes
   1,P01,print,impact_03,wall,lab_2,4.12,0.00,0.35,90,
   1,D01,distractor,red mug,raised,lab_2,4.60,0.40,0.74,,on the desk next to P01
   ```
   - `facing_deg`: which way the print faces (0 = along +x, 90 = along +y). Floor prints: `up`.

Put the door note up: *"Robot test in progress. The red patterns are paper props, not real."*

### Step 2: record (30–40 min)
```bash
python scripts/record_frames.py --set train --notes "session 1, layout A, all lights" 2>&1 | tee logs/rec_s1.log
```
(Session 4: `--set valid`.) One long recording is fine; stop and start a new one if the battery or
anything else interrupts. Drive slowly (≤ 0.3 m/s) with the remote. **For each print** (1–2 min):

| Pass | What to do |
|---|---|
| Approach | From about 3 m away, drive straight toward it and stop 0.5 m short |
| Side pass | Drive past it about 1 m away, so it slides across the picture |
| Turn | Stand 1.5 m away and turn slowly through 90°, so it enters and leaves the view |
| Floor prints | Approach from 2–3 m, stop **0.5 m short**. Never step on it |

**Then:**
- 3–5 minutes with **no prints in view**: empty walls, shelves, the distractors on their own;
- one slow full turn in the middle of each zone.

### Step 3: quick check (5 min)
Open 10 random frames in `outputs/frames/<folder>/images/`. Are the prints visible and sharp? Is
`metadata.json` showing a sensible number of frames (`frames`) and the image size (`image_size`)?

### Step 4: take it down
Take every print down, **after** the placement sheet is complete. Keep the prints flat in a folder for
the next session.

Then the [end-of-session steps](#end-of-every-session-15-minutes), plus **labelling** (below).

---

## Labelling in Roboflow (after each of sessions 1, 2, 3, 4, 5)

**Once:** in Roboflow, create a project: **Instance Segmentation**, name `go2-lab-stains`, classes
`impact`, `castoff`, `projected`, `drip`, `transfer`.

**Each session:**
1. **Upload** the session's `images/` folder. On the upload screen choose **"Add images to: Train"**
   (session 4: **Valid**; session 5: **Test**). **Never** use the random split or "rebalance".
2. Add the **tags** `s1` (session number), the lighting (`lights_full`, `lights_half`, `daylight`).
3. **Label** with Smart Polygon, then fix the outline by hand:
   - **one polygon per stain region**: the drops of one pattern that touch or nearly touch (gaps under
     about 1 cm) go in one polygon;
   - the class comes from the sheet ID (`impact_03` → `impact`), not from guessing;
   - **don't label distractors**;
   - a print too small or blurred to see: don't label it, tag the frame `hard`;
   - cut by the image edge: label the visible part.
4. **Which frames:** every frame with a print closer than about 1.5 m; every 3rd frame otherwise; about 1
   in 10 frames with no prints, marked **null** (they're negatives, keep them).
5. **Check:** open 20 random labelled frames at full size. Every print in view labelled? No distractor
   labelled? Tight outlines?
6. After session 3 (and again after 4 and 5): **Generate** a version (no augmentation, no resize) and
   **Export** as **COCO Segmentation**. Send me the zip, or the version number and a read-only API key.

---

## Session 5: the held-out test day (about 1.5 hours)

**This day is never used for training.** Its frames go only into Roboflow's **Test** split.

1. **Fresh map, before any prints are up** (the dog moves on its own; LAB_PLAN step 4):
   ```bash
   python scripts/map_zones.py --backend real --max-time 600 --video 2>&1 | tee logs/map_s5.log
   ```
2. **Layout E:** a new arrangement of 8–10 prints and 6 distractors in at least 3 zones, never used
   before. Include 2–3 floor prints where the dog has to pass (a doorway or corridor). Measure **every**
   item into `placements.csv` (session `5`). Check that `O` and the landmarks haven't moved.
3. **Three search runs**, each from a different start spot, driving like a searcher: through every zone,
   stopping and turning once in each zone, **not** straight at the prints:
   ```bash
   python scripts/record_frames.py --set test --notes "session 5, run 1, start lab_1 door" 2>&1 | tee logs/rec_s5_run1.log
   python scripts/record_frames.py --set test --notes "session 5, run 2, start shelves"   2>&1 | tee logs/rec_s5_run2.log
   python scripts/record_frames.py --set test --notes "session 5, run 3, start open_area" 2>&1 | tee logs/rec_s5_run3.log
   ```
4. Write down every floor print the dog stepped on (run number, item ID) in the `notes` of the session
   sheet.
5. **Keep layout E on the sheet.** It is put up again, exactly, when the dog searches on its own later.
6. Label about 150 frames into **Test** in Roboflow.

---

## Session 6: close-ups for analysis (about 1 hour)

Uses the kit's **analysis sheets**: true-scale impact patterns, and the same patterns with every stain
**×4 size** (their header says *"ANALYSIS SHEET: STAINS ×4 SIZE"*).

1. Tape 2 true-scale and 2 ×4 sheets on a wall (centre at camera height) and 1 of each on the floor. Write
   them into `placements.csv` (session `6`).
2. For each sheet, put the dog at each spot below with the remote, measure the lens-to-sheet distance,
   and record 10 s:
   ```bash
   python scripts/record_frames.py --set analysis --every 0.5 --seconds 10 --notes "session 6, impact_07 x4, wall, 0.5 m, straight" 2>&1 | tee -a logs/rec_s6.log
   ```

   | Sheet on | Spots |
   |---|---|
   | wall | 0.5 m straight on, 0.5 m at 30°, 1.0 m straight on, 1.0 m at 30° |
   | floor | 0.5 m and 1.0 m in front of the lens |

3. Always write in `--notes`: the sheet ID, ×1 or ×4, wall or floor, the distance and the angle.

No Roboflow labels needed for this session: the kit's ground truth is the answer.

---

## End of every session (15 minutes)

1. **Battery:** fill in `battery_end` in `sessions.csv`. Fill in the `recording_folder` of every row.
2. **Back up** the recordings off the laptop (a session is about 1–2 GB):
   ```bash
   cp -r outputs/frames outputs/zone_map outputs/goto outputs/real_check /media/$USER/<usb-drive>/go2_data_$(date +%m%d)/ 2>/dev/null
   ```
3. **Commit the sheets** (small text files; they're the ground truth). Push them to a data branch:
   ```bash
   cd ~/Unitree-Dog-Claude-Dog-
   git checkout -B lab-data
   git add Phase_2_Investigator/real_robot/lab_data/
   git commit -m "Lab data sheets, session N"
   git push -u origin lab-data
   ```
4. **Send me** (zip, or a link):
   - every `outputs/frames/*/metadata.json`, `frames.csv` and `map.png` (small);
   - 10–20 sample frames per recording;
   - for Session 0: **all** the calibration frames (`outputs/frames/*_calib/`), the `outputs/zone_map/real_*`
     and `outputs/goto/` folders, and `outputs/real_check/*`;
   - `logs/`;
   - after labelling: the Roboflow export or version.
5. **Take every print and the door note down.**

---

## If something goes wrong

| Symptom | Fix |
|---|---|
| `No interface with a 192.168.123.x address` | `nmcli con up go2-direct`, then `ip -br addr` |
| `No pose or LiDAR data from the dog after 15 s` | `python ../go2_stream/preflight.py`. Is the LiDAR on? Is `CYCLONEDDS_HOME` set? |
| The recorder saves 0 frames | The camera isn't streaming: check the camera line of `real_check`, and `preflight.py` |
| Frames are blurry | Drive slower, turn slower; use `--every 0.5` so more frames are sharp |
| Prints look washed out or too dark | Note the lighting in the sheet; it's still useful data. Skip only frames where nothing is visible |
| The remote doesn't move the dog | The recorder never controls the dog. Check the dog is standing and in normal (sport) mode |
| The terminal key doesn't stop the recorder | Ctrl+C. The frames are saved as they come in |

When something fails, ask Claude Code in the terminal (run `claude` in `Phase_2_Investigator/`), e.g.
*"record_frames saved 0 frames, read logs/rec_s1.log and tell me why"*.
