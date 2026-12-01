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
| **R** | [Room 101: the map and zones are ready](#room-101-the-map-and-the-zones-are-ready): go-to-zone straight away | Yes (go-to-zone) | **Yes** |
| **Z** | [Teach the dog the new room's areas](#teaching-the-dog-the-new-rooms-areas-zone-retraining): 5 recordings, labelled automatically in Room 101, then retrain | **No** | **Yes** |
| 1–3 | Stain detector training photos | Yes (the kit) | After Session 0 is sent and the kit arrives |
| 4 | Validation photos | Yes | After 1–3 |
| 5 | Held-out test day: search runs | Yes | After 4 |
| 6 | Close-ups for analysis | Yes (analysis sheets) | After 5 |

---

## Room 101: the map and the zones are ready

The room already has a LiDAR map: APEx-2.0's Room 101 map (CAD walls + TurtleBot SLAM, 96 % of the
floor seen; copied into `real_robot/room101/`). Your zone drawing is digitised on it
(`real_robot/room101/zones.yaml`): **zone_1 yellow, zone_2 blue, zone_3 red, zone_4 cyan.**
So the dog doesn't have to build a map first: it finds itself on this one and drives to the zones.

**Once on the laptop** (and again whenever `zones.yaml` changes):
```bash
python scripts/import_room_map.py            # -> outputs/zone_map/room101: open zone_map.png and check the zones
```

**The start spot:** put the dog **1 m in front of the TurtleBot dock, facing away from the dock** (into
the room). Every run that uses the map starts there: the dog turns one full circle and matches its
LiDAR to the map. The room is nearly mirror-symmetric, so the start spot is how it knows which way
round it is. If the dog isn't there, it says so and refuses to drive. (`--start X Y YAW_DEG` gives
another spot in room coordinates; `--start` with no numbers searches the whole map.)

| Command | What it does | Dog moves? |
|---|---|---|
| `python scripts/goto_zone.py --map outputs/zone_map/room101 --list` | The zones, their areas and goal points | No |
| `python scripts/goto_zone.py --map outputs/zone_map/room101 --backend real --zone 1 3 4 2` | Turns a full circle at the start spot to find itself, then walks to zone 1, 3, 4, 2 in turn | **Yes** |
| `python scripts/record_zones.py --map outputs/zone_map/room101 --notes "..."` | Records camera frames **labelled automatically** with the zone the dog stands in (you drive with the remote) | **No** (you drive) |

- **Go-to-zone in Room 101 needs no camera classifier:** the drawn zones decide where each zone is and
  whether the dog arrived. (Once you've trained the room classifier, it also adds a camera check on
  arrival.)
- **The TurtleBot:** keep it off (DDS domain 0, see "Connect the dog") and treat its dock as an
  obstacle. The dog never needs to go onto the dock.
- **LAB_PLAN steps 3–4 (the dog maps the room itself)** are optional here. Still worth one run, as a
  test of the dog's own mapping against this map.

## First time on this laptop (once, about 30 minutes)

```bash
sudo apt install -y git python3-venv
cd ~ && git clone https://github.com/CDJ7/Unitree-Dog-Claude-Dog-.git
cd ~/Unitree-Dog-Claude-Dog-/Phase_2_Investigator
claude                                                     # Claude Code in the terminal (reads CLAUDE.md)
```
Then the software setup (CycloneDDS, the Unitree SDK, the Python packages, the lab classifier file) is
[`../LAB_PLAN.md`](../LAB_PLAN.md) step 0. You can ask Claude Code to walk you through it.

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

**Connect the dog through the APEx lab router** (the same Netgear router as the TurtleBot):
1. Router on. **Dog:** an Ethernet cable from the Go2's Ethernet port to a **yellow LAN port** on the
   router. **Laptop:** its USB-Ethernet adapter into another LAN port (as for APEx). Keep the school Wi-Fi
   on for internet.
2. Power on the dog and wait until it stands.
3. Network profile `go2-router` (laptop gets 192.168.123.222 for the dog **and** 192.168.0.2 for APEx):
   ```bash
   real_robot/setup_router_network.sh detect             # FIRST TIME: find the adapter, e.g. enx00e04c68
   real_robot/setup_router_network.sh add enx00e04c68    # FIRST TIME ONLY: saves the profile "go2-router"
   real_robot/setup_router_network.sh up                 # every session: brings it up and runs the check
   ```
   `check` must say **PASS** for the primary address, the router and the dog.
4. Sensor check (the dog does not move):
   ```bash
   python scripts/real_check.py --seconds 15 2>&1 | tee logs/check_$(date +%m%d).log
   ```

`real_check` must say **PASS** on odometry, LiDAR and camera, and its **DDS address** line must show a
192.168.123.x address (if it shows only 192.168.0.x, run `real_robot/setup_router_network.sh add <iface>`
again). No router? A cable straight from the dog to the laptop still works: `nmcli con up go2-direct`
(LAB_PLAN step 1).

**Both robots on one router:** the Go2 and the TurtleBot both use DDS domain 0, so each can see the
other's traffic. For dog sessions, keep the TurtleBot off (or its ROS terminals closed). If you must run
both, watch for a slow TurtleBot link (APEx `ROBOT_TEST_PLAN.md`: wlan0 TX should stay ≲ 1 MB/s).
`real_check` It never moves the dog. Note the **floor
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
**New room (Dec 2026):** the room is divided by fixed structures, so use their corners and ends as the
landmarks: they are easy to measure and the LiDAR sees them well.
1. **Room 101:** use the map's own frame, so everything lines up with the dog's map: `O` = the room's
   (0, 0) corner, the **lower-left corner** in the map picture (where the glass end wall meets the long
   wall with the two pairs of doors); x runs along that long wall, y along the end wall (APEx
   `Connor_Room101/README.md`). Other rooms: pick a **wall or structure corner the LiDAR can see**, near
   the door. Put a tape cross on the floor there and write `O` on it.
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

### 0.6b Calibrate the camera (5 min, laptop only)
1. Open one frame of the **pitch** recording (0.3): `outputs/frames/<time>_calib/images/f_000002.jpg` in any
   image viewer that shows pixel coordinates. Note the **row** (y pixel) of the 1.00 m tape and of the
   2.00 m tape, in the middle of the image.
2. Run, with the lens height you measured in 0.2:
   ```bash
   python scripts/calibrate_camera.py --camera-height 0.41 --tape-rows 612 448 2>&1 | tee logs/calibrate.log
   ```
   (your numbers instead of 0.41, 612 and 448). It finds the checkerboard in the 0.4 recordings and
   writes `outputs/camera_calib/camera.json`: the lens model, the field of view, the pitch, and the
   height worked out from the two tapes as a cross-check.
3. **Check:** `RMS` under 1 px, and `corners.png` shows coloured corners on the boards. If it says the board
   was found in too few frames, re-record 0.4.
4. **Send `camera.json` and `corners.png`.** The real-dog stain search places floor stains with them: in
   simulation, 1° of pitch error moves a floor stain by a median 3.6 cm, and 2 cm of height error by 4.7 cm
   (`docs/media/stage_c/ground_projection_validation.json`).

### 0.7 Map the lab and go-to-zone trials (about 1 hour; **the dog moves on its own**)
> **Room 101:** the map and zones are ready ([Room 101](#room-101-the-map-and-the-zones-are-ready)): go-to-zone
> works without mapping, so steps 3–4 are optional. For go-to-zone use `--map outputs/zone_map/room101`.
>
> **Another new room: teach the dog the room's areas first.** The old lab model only knows lab_1, lab_2,
> open_area and shelves. Do [**Teaching the dog the new room's areas**](#teaching-the-dog-the-new-rooms-areas-zone-retraining)
> (below) before this step: once `training/train_room_zones.py` has installed
> `perception/models/room_zones.pt`, `map_zones.py` uses it automatically and the map shows your areas.
> Mapping without it still works (LiDAR map, relocalisation, driving), but the zone colours and names
> on the map are meaningless.

Follow **[`../LAB_PLAN.md`](../LAB_PLAN.md) Part 1, steps 3–6** exactly: a short map, the full map, the
go-to-zone trials on the same boot, then the trials after a reboot. Write each trial into
`real_robot/lab_data/goto_trials.csv`:
```
date,trial,step,start_zone,target,dog_said_arrived,really_in_target,notes
2026-12-01,1,5,lab_1,lab_2,Y,Y,
```

### 0.8 Area boundaries (10 min)
On the sketch from 0.1, draw where each of the room's areas (the names in `real_robot/room_zones.yaml`)
begins and ends, and measure each boundary's x / y from `O` (2–4 points per boundary). Add them to the sketch photo. This lets me score the
dog's zone map cell by cell, as in simulation.

### 0.9 End of Session 0
Do the [end-of-session steps](#end-of-every-session-15-minutes). Then **tell me Session 0 is done**. I
use the calibration to build the floor-plane positions, and generate the stain-print kit.

---

## Teaching the dog the new room's areas (zone retraining)

The dog's map gets its zone names from a camera classifier (a ResNet18, the same recipe as Test 2's lab
model). For the new room it learns from frames you label while driving. **No red prints. The dog never
moves by itself: you drive with the remote.**

| Step | What | Time |
|---|---|---|
| A | Name the areas (once) | 5 min |
| B | Record 5 labelled sessions, ideally on different visits | 10–15 min each |
| C | Train and test | 15–40 min on the laptop |
| D | Map the room with the new model, then go-to-zone trials | as LAB_PLAN steps 4–6 |

### A. The areas' names
**Room 101: done.** They are `zone_1` (yellow), `zone_2` (blue), `zone_3` (red), `zone_4` (cyan), in
`classes:` of `real_robot/room_zones.yaml` and in `real_robot/room101/zones.yaml`. To rename one, change
it in **both** files, then rerun `python scripts/import_room_map.py`. **Don't reorder the names after the
first recording**: recordings store the zone number.

(Another room without a map: put one name per area in `classes:`, in the order of the keys 1, 2, 3, ...)

### B. Record (5 sessions)
**Room 101: automatic labels from the map** (recommended):
```bash
python scripts/record_zones.py --map outputs/zone_map/room101 --notes "zones 1, morning, lights on" 2>&1 | tee logs/zones_1.log
```
1. Put the dog at the start spot (1 m in front of the TurtleBot dock, facing away from it).
2. When asked, **turn the dog one full circle slowly with the remote** (about 15 s), then press Enter. It
   prints `[relocalise] ... OK` with its position on the map, or refuses (wrong spot: move it, re-run).
3. Drive around. Each frame is labelled with the zone the dog **stands** in on the map; outside the four
   zones nothing is saved. The status line shows `AUTO`, the zone and the counts.
4. Every 2 s it checks the live LiDAR against the map. If the fit drops (odometry drift, people around
   the dog) it shows `DRIFT?` and stops saving until the fit is back. If it stays, finish (`q`) and start
   a new run from the start spot.
5. Keys still work: `1`..`4` force a zone, `a` goes back to automatic, `0` = don't save, `p` = pause,
   `q` = finish.

**Without a map (keys only):** `python scripts/record_zones.py --notes "..."`. Then you label:
- It saves 5 frames per second **while an area key is active**, into `datasets/room_zones/run_000`,
  `run_001`, ... (one run per command).
- **Keys, in the terminal:** `1`..`N` = the dog is now standing in that area; `0` = between areas /
  don't save; `p` = pause; `q` = finish.
- **Label by where the dog stands, not by what it sees.** Press the area's key as the dog's body
  crosses into it; press `0` while it's in a doorway or on a boundary.

**Either way:**
- **In every area:** walk its whole floor, and turn a **full circle slowly** at 2–3 spots, so it sees the
  area from every direction (looking out of an area into the next one is exactly what confused Test 2).
- **Aim for similar amounts per area.** The status line shows the count per area. 200–400 frames per
  area per session is plenty (about 1 minute of driving per area).
- **Make the sessions different:** another time of day, blinds open/closed, a different route and start
  area, people's bags and chairs wherever they happen to be.

**How the sessions are used:** the **last** run is the test session (never trained on), the
**second-to-last** chooses the best epoch, all earlier runs train (Test 2's rule: whole sessions, so
near-identical neighbouring frames never leak into the test). So **make the last two sessions normal,
complete ones that visit every area.** At least 3 runs are needed; 5 is better (Test 2 used 5).

A bad recording (wrong key held for a while, the dog fell): delete that run folder right away, before
recording the next one, so the numbering stays in order.

### C. Train and test
```bash
python training/train_room_zones.py --check                        # runs, frames per area, the split
python training/train_room_zones.py 2>&1 | tee logs/train_zones.log
```
- `--check` warns if an area is missing from training, validation or test: record that area again.
- Training uses Test 2's code unchanged (ImageNet ResNet18 fine-tuned, 8 epochs, the best validation
  macro-F1 kept). The first run downloads the ImageNet weights once (needs internet: keep the school
  Wi-Fi on). It uses `PHASE2_THREADS` CPU threads (default 2; `export PHASE2_THREADS=6` if the laptop is
  free).
- It prints the **test session** score (accuracy, macro-F1, recall per area, against always guessing the
  biggest area) and writes `outputs/room_zones/resnet18/test_metrics.json`.
- It installs the model as `perception/models/room_zones.pt` (not in git, 45 MB).
  `real_check.py` and `map_zones.py` use it from then on (`--model` overrides).

**What's good enough:** Test 2's lab model scored 0.814 on its held-out session. An area with recall
much below the others usually means it looks like a neighbour from inside: record more of it, turning
in place, and retrain (each retrain uses all the runs).

### D. Use it
1. `python scripts/real_check.py`: the zone classifier line should name the area the dog stands in.
2. Map the room again (LAB_PLAN step 4): the map now shows your areas.
3. Go-to-zone trials with your area names (LAB_PLAN steps 5–6):
   `python scripts/goto_zone.py --map outputs/zone_map/real_<time> --list`.

**Send me:** `outputs/room_zones/resnet18/test_metrics.json`, `history.json` and `train_config.json`,
`logs/train_zones.log`, the new `zone_map.png`, and the go-to-zone sheet.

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
