# Crime-dog mapping: points of interest and the crime path

The Go2 maps a room it doesn't know, avoids objects (and floor stains), collects **points of interest** a
detective should look at (blood-like stains, objects) on a map, and reconstructs the likely **crime path**:
where the victim was most likely attacked and where they most likely ended up. No body is needed, and no
bloodstain-pattern analysis (the real camera is too low-quality for it): stains only count as "a mark here,
this big, on this surface".

Built simulation first (MuJoCo scenes with ground truth to measure against), with the same code running on
the real dog over Wi-Fi.

```mermaid
flowchart LR
  L[LiDAR] --> M[Occupancy map<br/>navigation/occupancy.py]
  M --> E[Frontier explorer +<br/>camera patrol]
  E -->|path| D[Local driver:<br/>pure pursuit or TD7 policy]
  D --> G[Safety layer /<br/>10 cm guard]
  G --> DOG((Go2))
  C[Camera] --> S[Stain U-Net<br/>GPU]
  C --> Y[YOLO-World<br/>GPU]
  S --> P[POI map<br/>analysis/poi_map.py]
  Y --> P
  P --> R[Crime path<br/>analysis/crime_path.py]
  M -->|walls| R
  R --> OUT[map.png, pois.json,<br/>reconstruction.json]
```

## Parts

| Part | File | What it does |
|---|---|---|
| GPU setup | `gpu.py` | `setup_gpu()`: picks CUDA, TF32, cuDNN autotune. Used by every model below. |
| Stain segmentation | `perception/stain_net.py`, `training/train_stain_net.py` | Small U-Net (16-128 channels) marking stain pixels. Trained on the GPU on 5,400 simulator views with pixel-exact masks (`scripts/build_stain_dataset.py`). |
| POI detector | `perception/poi_detector.py` | Stain regions (the U-Net, or colour rules without it) + YOLO-World objects (knife, bat, pipe, phone, shoe, ...; FP16 on the GPU, ~13 ms per frame). Placed in the world with depth. |
| POI map | `analysis/poi_map.py` | Merges repeated sightings; saves `pois.json`. |
| Crime path | `analysis/crime_path.py` | Attack spot, two final-location hypotheses, trail, nearby weapon-like objects, with plain-English reasons. |
| Mission (sim) | `scripts/crime_mission.py` | Explore + patrol + detect + reconstruct + map picture. `scripts/batch_missions.py` runs many. |
| Learned local driver | `navigation/rl/goal_env.py`, `train_td7.py`, `driver.py` | Goal-reaching env with the Go2's real 0.70 x 0.32 m body and floor stains as no-step zones; TD7 (from APEx-2.0) on the GPU; plugs into the explorer with `--driver td7:<file>`. |
| Real dog | `real/go2_session.py`, `real/real_go2.yaml`, `scripts/real_mission.py` | The real Go2 behind the simulator's interface: LiDAR voxel map -> scan, floor-plane + LiDAR depth, every command through the 10 cm guard. `scripts/check_real_adapter.py` runs this code path against the simulator. |

## How the crime path is reconstructed

1. **Attack spot.** Staining higher than 0.3 m on walls/furniture is spatter. The group with the most staining
   marks the attack; the victim stood 0.5 m out from that wall. Floor stains at the foot of the wall are fallen
   spatter (they support the attack spot, nothing more).
2. **Final location, two hypotheses** (stains alone can't tell who was bleeding):
   * *collapsed near the attack*: the largest floor staining within 1.5 m of the attack spot (or the spot itself);
   * *moved along the trail*: the far end of a chain of floor stains leading away (the victim walking away, or
     the attacker leaving with a dripping weapon).
3. **Floor only (no spatter).** The stains form a drip trail. **Which way it runs cannot be told from drop
   positions**: that needs the drops' tail shapes, i.e. a good camera. Both ends are reported. The end nearer a
   wall is taken as the attack end (assumption: a hurt victim ends up against a wall), with "slumped against the
   nearest wall" as the first final-location hypothesis.
4. **Only confirmed stains count**: seen at least 3 times (a red object in shadow passed the colour test once or
   twice and outweighed the real spatter).

## Results (simulation)

Errors are distances (m) between the reconstruction and the ground truth: the victim's position at the attack,
and their final position. Random scenes: r200-r299 were used for tuning, **r300-r399 were held out** and only
scored at the end.

**Reasoning alone** (ground-truth stain clusters as input, i.e. a perfect detector):

| Scenes | n | attack mean | attack < 1 m | best final < 1 m |
|---|---|---|---|---|
| Held-out test, all | 99 | 0.85 | 77% | 64% |
| ... wall spatter | 82 | 0.78 | 85% | 71% |
| ... floor only | 17 | 1.20 | 35% | 29% |

**Full missions** (explore, patrol, detect, reconstruct; the detector's errors included):

| Missions | n | attack mean | attack < 1 m | best final < 1 m |
|---|---|---|---|---|
| Tuning scenes, colour rules | 20 | 2.90 | 15% | 15% |
| Tuning scenes, stain U-Net | 20 | 1.42 | 60% | 50% |
| **Held-out test, stain U-Net** | 20 | **1.75** | **50%** | **60%** |

**Stain detection** on 10 validation scenes (regions; a region is found if it overlaps the true mask):
colour rules precision 0.41 / recall 0.31; stain U-Net **0.60 / 0.54**.

**Learned local driver.** In the 2-D training world (200 held-out episodes):

| Driver | success | gave up (severe collision) | collisions / episode | steps on a stain / episode |
|---|---|---|---|---|
| Look-ahead follower (pure-pursuit-like) | 52.5% | 47.5% | 12.1 | 1.8 |
| **TD7 policy** (1 M steps, ~1.8 h on the RTX 4000) | **83.5%** | **13%** | **7.0** | **1.1** |

In full MuJoCo missions (the same 20 tuning scenes, stain U-Net):

| Driver | contact episodes | attack mean | attack < 1 m | best final < 1 m |
|---|---|---|---|---|
| Pure pursuit | 33 in 5 of 20 missions | 1.42 | 60% | 50% |
| **TD7 policy** | **3 in 2 of 19** | **1.11** | **68%** | 53% |

(One TD7 mission, r205, starts in a small closed-off area and confirmed no stains: no reconstruction. Pure pursuit
"found" one there 2.7 m off.) The TD7 driver is the default for sim missions when `weights/td7_driver.pt` exists;
on the real dog it is opt-in (`--driver td7:weights/td7_driver.pt`) until it has been tried there.
The held-out test missions above were run with pure pursuit.

## Run it

```bash
cd ~/Unitree-Dog-Claude-Dog-/Phase_2_Investigator
# one mission in the sim (outputs/mission/<id>/map.png, pois.json, reconstruction.json)
python scripts/crime_mission.py --scenario 5
python scripts/crime_mission.py --random 305 --driver pursuit      # default: TD7 if weights/td7_driver.pt exists
# many missions, summary of errors
python scripts/batch_missions.py --seeds 300-319 --workers 3
# reasoning only, against ground truth
python evaluation/run_crime_path_eval.py --split test --quiet

# GPU training
python scripts/build_random_scenes.py --seeds 200-399 --workers 8      # scenes (CPU)
python scripts/build_stain_dataset.py --seeds 200-299 --workers 6       # stain views + masks (CPU)
python training/train_stain_net.py --epochs 30                         # U-Net, ~6 min on the RTX 4000
python -m navigation.rl.train_td7 --timesteps 1000000                  # TD7 driver, ~2 h (GPU + 1 CPU core)
cp runs/td7_goal/best_td7.pt weights/td7_driver.pt                     # use it in missions

# real dog (Wi-Fi, dog standing, someone ready to press SPACE; run in your own terminal)
python scripts/check_real_adapter.py --scenario 5                       # real code path on the sim first
python scripts/check_real_adapter.py --random 201 --explore 200 --patrol 120 --verify 240   # + verification
python scripts/real_mission.py --ip 192.168.0.10 --dry-run              # senses only, never moves
python scripts/real_mission.py --ip 192.168.0.10 --extent 8 8           # full run: explore, patrol, verify
```

## Real-dog run: evidence photos, windows, verification

A real run has three phases: **explore** (LiDAR frontiers, paths planned around obstacles, up to `--explore`
900 s), **patrol** (camera viewpoints until every reachable floor / wall surface was in view, `--patrol` 600 s),
**verify** (`--verify` 420 s). `--extent W H` (default 8 x 8 m, centred on the start) must be bigger than the
room: free space reaching its edge ends exploration early (that is what stopped the 3 x 3 m test run after 20 s).

* **Evidence** (`analysis/verify.py`): every stain sighting is saved (`sightings/`, crops; `frames/`, annotated
  frames, 1 per s) with where the dog and camera were. Every processed frame's camera pose is kept too.
* **Verification**: sightings are clustered into candidates (one per mark). Each gets the number of frames it was
  detected in, the number of frames it was *in view* (projected into the image, in range, not behind a wall), the
  number of distinct viewpoints, and a rank by photo count. The dog then drives back to the 1-2 spots it saw
  each candidate from most clearly (with room to turn), faces it, and takes 6 photos per view: detected in at
  least half -> **confirmed**; in view but not detected -> **rejected**; not revisited -> **probable** (>= 6
  frames, >= 2 viewpoints, hit ratio >= 0.3), **unconfirmed** (>= 3 frames) or **rejected**. Only confirmed +
  probable stains go into the reconstruction. `report.html` shows every candidate with its photos and verdict.
* **Windows** (`navigation/windows.py`): YOLO-World also looks for "window" / "glass door" (not POIs). Rays
  through each detection's columns find the wall under it on the LiDAR map (labelled window); floor-length glass
  the LiDAR saw through becomes a virtual wall at the floor line, so the planner stops there. A cell needs
  detections (confidence >= 0.4) from 3 viewpoints 0.5 m / 30 deg apart. On sim scene r201 it found the
  bathroom window and labelled one interior wall wrongly (YOLO-World calls pictures / doorways windows sometimes).
* **Long runs**: results are checkpointed every 30 s (`progress.json`, `pois.json`, `sightings.json`); a dropped
  camera frame is skipped; no LiDAR for 5 s (Wi-Fi lost) stops the dog and ends the run with what it has; any
  crash still writes the outputs.
* **Camera calibration** (`scripts/calibrate_camera.py`, 2026-12-02): one 9 x 9 cm red vinyl piece at 9 measured
  floor spots, lens 37 cm high: pitch -1.3 deg (level, not the guessed 10 deg down), horizontal FOV 86.5 deg. Floor
  positions: median error 7.7 cm (the old values: 77 cm, which is why the first real map placed stains wrongly).
  The fitted yaw (-5.2 deg) was the tape line being off the dog's heading, so yaw is 0.
* **Red-vinyl detection** (`real/real_go2.yaml`, `detector`): the sim-trained stain U-Net does not see the vinyl,
  so the real dog uses the colour rules, without the "vivid red = dyed object" rule (vinyl is vivid red), on a
  960 x 540 frame (a 9 cm piece 2 m away is ~36 px; ~10 px, mostly glare, at 480 x 270), floor stains only (the
  lab's other faint red regions are all above the floor) and within 2.5 m. Glossy vinyl reflects the ceiling
  lights at grazing angles, so the patrol counts floor as seen only 0.75-1.5 m from the camera, and the
  verification counts a mark as in view only within 1.8 m.
* Sim check, r201 (faint drip droplets, much harder than red vinyl): 15 candidates; the 3 rejected without a
  revisit were all ~4 m from any true stain; 4 confirmed on revisit, all within 0.45 m of a true cluster;
  several were not revisited (time budget, or blocked by the bed).

## Limitations

* **Floor-only scenes are the weak spot** (35% of attack spots within 1 m even with perfect detection): the
  direction of a drip trail is not in the drop positions.
* **Everything learned is simulation-trained.** The stain U-Net has only seen simulated stains and rooms; on the
  real dog compare it with the colour rules (`POIDetectorConfig(stain_model=None)`) before trusting it. YOLO-World
  is a general model, but the sim's props are simple boxes, so its object scores here say little.
* **Real dog: one short run so far.** The camera is calibrated (above); the lens's barrel distortion is not
  modelled (up to ~20 cm error at the image edges). The real session was run
  against the simulator (`check_real_adapter.py`: attack 0.79 m, 0 collisions on scene 5).
* **Low obstacles** (~0.2 m boxes) are seen late by the simulated LiDAR (lowest ray 7 deg down), so the dog
  sometimes brushes one with a leg: 33 contact episodes in 5 of 20 tuning missions with pure pursuit, 3 in 2 of
  19 with the TD7 driver.
* **Model weights are not in git** (`*.pt` is gitignored): `weights/stain_unet.pt` and `weights/td7_driver.pt`
  are on the lab laptop; the commands above rebuild them (about 2.5 h in total).
* The scenes come from one random generator: the rules were checked on held-out scenes, but all scenes share its
  assumptions (for example, a drip-trail victim sits against a wall).

## One decision loop instead of explore -> patrol -> verify (2026-12-02)

Run 20261202_175007 took 14.5 min: explore 3:15, camera patrol 3:28, verify 7:49, average speed 0.035 m/s, and the
verify phase rejected the real tape (revisit photos 2-3.5 m away placed it 0.5-1.3 m off). The mission is now one
loop (`navigation/mission_policy.py`, default in `scripts/real_mission.py`; `--phased` keeps the old run):

* **Options** at every decision: up to 6 frontiers, 4 camera viewpoints (unseen floor / walls), 4 checks of
  promising stain tracks (a spot 0.8-1.3 m from the track, facing it), or stop. Each is described by the same
  12 option + 8 global features on the dog and in training.
* **Tracks** (`analysis/tracks.py`, after go2-semantic-nav's object graph): every stain photo carries a position
  sigma that grows with range (0.04 + 0.05 r + 0.04 r^2); it joins the compatible track or starts one; a track's
  position is the inverse-variance mean, so close photos decide where a piece is. A track is **confirmed** when
  >= 3 photos from >= 2 viewpoints within 1.6 m are vinyl-like (similarity >= 0.6): on the way past, no trip back.
  On run 20261202_175007 it turns 73 candidates into 35 tracks and confirms 4 tape tracks from exploration alone.
* **Policy**, distilled (`navigation/rl/distill_mission.py`) in a 2-D whole-mission environment
  (`navigation/rl/mission_env.py`: sim floor maps + clutter, 3-7 tape pieces on floor/walls, 3-10 red distractors,
  the dog's map/coverage/tracks built with the real code, detection and position-error model fitted to the real
  runs). Teacher: tries every option in a copy of the world (privileged: true walls, tape, distractors) and
  completes the mission with a base policy; student: MLP on observable features, cross-entropy to softmax(Q/2),
  DAgger roll-ins. Score: 10 x tape confirmed - 8 x false confirmed - 15 x unmapped fraction - 2 x minutes.
  Ideas from Co-NavGPT2 (a global planner choosing among described frontiers), TARE / Go2_planner_suite (value per
  travel time over frontiers and viewpoints), go2-semantic-nav (object tracks, reachable stand-off goals).
* **Less dead time**: 0.40 m/s forward, 0.18 side, 0.70 rad/s (was 0.25 / 0.12 / 0.45; the guard's stopping
  distance grows with speed), stuck after 5 s (was 8), back off 0.6 m (was 1.0), walking backwards / sideways out
  of tight spots (`PurePursuit.command_omni`).

Distillation notes (2026-12-03): on the teacher's labels a random choice gives up 7.7 points per decision against
the best option, the student 6.0. The teacher's 2-rollout values are noisy, so the student mostly learns to avoid
bad options. Things that did not help: the CEM-tuned heuristic inside the teacher (v2: 17.8 / 18.0 / 16.6 against
20.2), softer or sharper targets (tau 1 / 4), larger networks (3 x 128 overfits: 6.6-7.0). The 2 x 64 student
(`weights/mission_policy.pt`) stays the default.

## Multi-room buildings (2026-12-03)

Three buildings generated from floor plans (`sim_env/buildings.py`: apartment 10 x 7 m / 5 rooms, office floor
14 x 8 m / corridor + 6 rooms, warehouse 12 x 9 m / rack aisles + lab + office), scenarios 6-8 with 7-8 red
vinyl / tape pieces each (floors and walls, every room) and 4-5 red objects that are not vinyl.
`scripts/building_missions.py` runs the real dog's code path in each (guard, navigator, detector, tracker, the
distilled policy) and writes a 3-D LiDAR map (`analysis/lidar_map.py`: every full-height LiDAR point in 5 cm
voxels -> `lidar_map.ply` + a 3-D / top view with the points of interest). Results: README, *Multi-room
buildings*. First run: floor pieces 14/16 + 1 probable, wall pieces 0/7, no false confirmations, 3.7-5.6 min
(`docs/media/buildings/before_wall_fix/`). After the wall fixes below: 19/23 (wall 5/7, floor 14/16), no false
confirmations, 4.5-10 min, no collisions.

Fixed on the way (all apply to the real dog too):

* **LiDAR free space through walls.** A scan bin without a return was free out to 8 m. The obstacle band
  (body z -0.2..0.3 m) holds few voxels at range, and the simulated LiDAR fewer still, so the grid cleared free
  space behind walls; the dog then chased frontier goals outside the building (5 min of a 10 min office run).
  Now a bin without a return clears only 2 m (`lidar.no_return_free_m`).
* **Stop rule.** LiDAR maps a room from its doorway, so the map looked finished while the camera had seen 30-40 %
  of the floor; the policy stopped and every piece in the rooms it never looked into was missed (office 1,
  office 2, meeting room). Stop is now offered only once the camera has seen 70 % of the floor and 50 % of the
  surfaces, or nothing is left to look at (`mission.min_camera_*` in `real_go2.yaml`, `--min-camera`).
  Without it: 11/23 pieces in 1.3-3.3 min (82-84 % mapped in two buildings;
  `docs/media/buildings/ablation_no_stop_rule_summary.json`); with it 14/23 + 1 in 3.7-5.6 min (`before_wall_fix/summary.json`).
  The two runs also differ in the cut-off-photo rule below, so this is not a clean comparison of the stop rule alone.
* **Pieces cut off by the image edge.** Part of a 55 x 40 cm red bath mat looked vinyl-sized and was confirmed
  twice. A track now needs one uncut, vinyl-like photo (up to 2.6 m) besides its close ones; up close a tape
  strip almost always runs off the bottom of the frame, so cut-off close photos still count.
* Simulator camera calibration of the mark model: `sim_env/config/vinyl_sim.yaml` (the real dog's is in
  `real_go2.yaml`): with the real 41 px background window a piece 1 m away is wider than the window and is
  measured hollow; the sim uses 101 px and its own size band (9 cm piece 17-56, strip 50-110, mat / toy box
  280-920).

### Wall pieces (2026-12-03)

0 of 7 wall pieces were found in the first run. Each step below was found by looking at the photos and depth of
the misses and false confirmations (runs `outputs/buildings_v3_*` to `_v13_*`; the final one is in `docs/media/buildings/`):

* **No depth on walls.** The real session's camera depth is the floor plane plus LiDAR points splatted into the
  image. Close to a wall the simulated LiDAR's lowest ray passes above a piece 25-30 cm up (the real voxel map is
  sparse low down too), so the piece got the floor-plane depth: dropped, or put on the floor behind the wall.
  `RealGo2Session._map_depth` now casts each pixel column through the occupancy grid (which `run_mission` hands to
  the session) and gives pixels that meet the first wall at 0-0.6 m height (`camera.map_depth_z`) its depth. A floor
  hit beyond that wall is never used. With this alone: wall pieces 6/7 found, but 4 false confirmations.
* **Through doorways.** The scan's +-2 deg fill makes walls reach a few cm into door gaps, so a red bin far down
  the corridor took a door frame's depth and looked vinyl-sized. Map depth is not trusted within 4 deg of a jump
  of more than 0.4 m (`camera.map_depth_edge_deg`, `map_depth_jump_m`).
* **Unlike the vinyl overall.** A bath mat, a toolbox and a toy box were confirmed from a few close photos of part
  of them; over all their photos their similarity was 0.07-0.10 (every real piece: >= 0.62). A candidate below
  `reject_below` (0.35) is now "not a mark" even if its track was confirmed.
* **Slivers behind edges.** A blob much nearer than the depth on either side of it (x 1.4 and +0.5 m) is the visible
  part of something behind an edge (a fire extinguisher behind a rack): it counts as cut off
  (`analysis/verify.occluded`). Pixels with no depth beside it are no evidence.
* **Simulator camera model.** The sim harness stretched the 4:3, 75 deg sim image to the dog's 16:9 frame and used
  the dog's 86.5 deg model: directions were up to ~5 deg off near the image edges (positions 10-20 cm off, depth
  on the wrong columns). `vinyl_sim.yaml` now gives the sim camera's own model; floor pieces are placed within
  0-2 cm instead of 8-19 cm. Sim only; the real dog keeps its calibration.
* **Checks that cannot see.** A wall piece in a narrow pocket between a desk and a shelf was seen 3 times but never
  checked: its only check spot was within 0.5 m of a frontier goal the dog had just visited, and visited goals were
  blacklisted for checks too (now only unreachable ones are); the check spot then chosen was behind the shelf
  corner, so check spots now need a line of sight on the map, and may be up to 1.8 m away
  (`OptionConfig.check_far`) when no closer spot has room to turn.

Tried and not kept: a stricter surface-coverage stop rule (0.65): missions of 5-10 min and a false confirmation, no
more pieces; not stopping while any frontier is left (`--explore-all`): 6-10 min, the office still not fully
explored; 80 % floor coverage: no gain in the office, one false confirmation.

Open: the office's meeting room (behind its table) and store room (too cluttered for the dog's 0.45 m turning room)
are skipped; the policy stops with frontiers left; mission times grew to 4.5-10 min (the warehouse hit the 10 min
limit); one run per building, and results vary between runs. The training environment (`navigation/rl/`) still
uses the old check-spot blacklist; the distilled policy was not retrained.

## First real-dog runs with the single decision loop (2026-12-05)

These were two runs on the real Go2 over Wi-Fi, in a lab room of about 12 x 10 m. The user placed 12 red vinyl pieces:
7 on walls (cabinet sides) and 5 on the floor. More pieces were behind the main wall. Both runs used
`scripts/real_mission.py` with the defaults: the distilled policy and the 10 cm guard. Someone stood by the dog.
Files, photo sheets and the user's labels are in
[`docs/media/real_runs/20261205/`](media/real_runs/20261205/labels.md).

Before the first run, a 20 s dry run (`--dry-run`) checked the sensors. The Wi-Fi link came up first time, the LiDAR
gave 19,044 points, and the camera found a floor piece in all 40 frames. A planar scan, from a scratch script that
sent no motion commands, showed obstacles 0.75-2.4 m away on both sides and open floor ahead.

| Run | Area | Mission | Confirmed | Other real pieces seen | False confirmed | Rejected |
|---|---|---|---|---|---|---|
| 1 (`20261205_173043`) | 8 x 8 m box | 125 s, stopped by itself | 2: 1 real (floor) + 1 false | 2 probable (floor, wall) + 1 rejected (two floor pieces side by side) | **1** (a red-orange part on a floor rail) | 24 |
| 2 (`20261205_175532`) | 12 x 10 m box | 104 s, stopped by itself | **6, all real** (3 floor, 3 wall) | 1 unconfirmed (wall) | **0** | 19 |

There were no guard stops in either run. The dog's own obstacle avoidance was switched off for the mission and
switched back on afterwards.

![Run 2: one frame per piece](media/real_runs/20261205/run2_frames_C0-C6.jpg)

*Run 2: one camera frame per candidate, with the photo of that candidate boxed in yellow. C0, C2, C4 and C6 are on
the long cabinet's side, 22-42 cm up. C1, C3 and C5 are on the floor.*

**What the runs showed:**
* **Two floor pieces side by side were rejected** (run 1, C14). The detector joins red pixels less than 12 px apart
  into one region. Two pieces then fill their joint outline badly (0.25-0.49), so the pair scored similarity 0.
  Floor regions made of separate parts are now split
  (`POIDetectorConfig.split_fill_ratio`). In 8 of the 9 saved frames, the pair now splits into two vinyl-shaped
  pieces with fill 0.64-0.88. Walls are not split: there, splitting made the lab's red clutter look like vinyl
  (orange terminal blocks, a toolbox, patterned clothes). The sim buildings gave the same results as before.
* **Run 1's false confirmation** was a small red-orange part on a rail lying on the floor, at similarity 0.62. In
  run 2 the same part was correctly rejected (C7, similarity 0.31).
* **Mixed tracks.** Tracks are grouped by floor position only. A wall piece low on a cabinet and a floor piece at
  its foot can share a track, along with the orange terminal blocks seen through a nearby cabinet window. In run 2,
  C0 has 3 terminal-block photos (s137, s140, s142) among 50, and C5 mixes a floor piece with the wall pieces above
  it. The pieces were still found, but such a pair can be counted once, at a position between the two.
  Next step: compare heights when grouping.
* **Room not fully mapped.** Run 2 covered only the aisle between the cabinet rows, about 7 x 3.5 m. It stopped with
  no reachable frontier left. The dog needs gaps of about 0.6 m: a 0.36 m body plus the 10 cm guard on each side.
  The box was not the limit: the map ends well inside it. The pieces behind the main wall were never seen.
  Missions now save `map_grid.npz` (the occupancy grid and the path), so the next run shows where the map closed.
* **The box follows the odometry axes**, not the dog's heading at the start. In run 2 the dog faced 78 deg off
  them, so the box's 10 m side ran along the room's 12 m length.
* The crime-path reconstruction on the report treats the vinyl as spatter. It has no meaning in these runs.

### Run 9: whole room, camera check, photo tour and review window (2026-12-05)

Runs 3-8 tried to reach the far side of the room (a wall sweep, a fixed box); none did, and they are not reported
here. Run 9 used the new defaults of `scripts/real_mission.py`:

* **Explore first** (`ExploreFirstPolicy`): while any frontier is reachable, only frontiers are chosen (in the
  distilled policy's order); checks wait for the photo tour. No box: the map is 30 x 30 m around the start.
* **Camera check on the LiDAR map** (`mapping/camera_freespace.py`): in each camera frame, the floor is followed up
  every image column to where it ends. Cells seen as open floor 3 or more times overrule LiDAR walls in the planning
  map; a floor end at a LiDAR wall confirms it. The camera never adds walls, and the 10 cm guard still uses the raw
  LiDAR.
* **Photo tour**, planned from the directions each piece was seen from. The detector must find the piece in the
  photo (after turning 25 deg each way if needed), or the photo is labelled NOT FOUND.
* **Review window** (`analysis/review_gui.py`): every photo, yes / no labels, and "Go to it" to send the dog back to a
  piece for a new photo. Then the dog walks back to its start.

Results (files in [`media/real_runs/20261205/`](media/real_runs/20261205/labels.md), `run9_*`):

* The search stopped by itself at 111.7 s (no reachable frontier left); 16 candidates: 4 confirmed, 1 probable,
  1 unconfirmed, 10 rejected. No stuck events.
* The photo tour took 112.5 s and photographed 6 pieces from 1.05-1.47 m: 4 found in the photo (0.27-0.63 m from
  where the map put them), 2 not found.
* **The user labelled 3 of the 6 as vinyl** (C0 floor, C1 wall, C3 wall) and 3 as not vinyl (C2, C4, C5). Of the 4
  photos where the piece was found, 3 were labelled vinyl; both NOT FOUND photos were labelled not vinyl.
* The dog walked back to within 0.18 m of its start.
* The room was still not fully covered: the search ended inside the dog's own section of the lab, closed in by
  cabinets on the map. The camera check did not open a way out.

![Run 9: the photo tour](media/real_runs/20261205/run9_photo_tour_sheet.jpg)

*Run 9's photo tour. Yellow ring: the detector found the piece in the photo. Red dashed ring: where the map put it,
not found in the photo. User's labels: C0, C1 and C3 vinyl; C2, C4 and C5 not vinyl.*

![Run 9: map](media/real_runs/20261205/run9_map.png)

![Run 9 in the review window](media/real_runs/20261205/run9_review_window.png)

*The review window on run 9 (`python scripts/review_gui.py outputs/real_mission/20261205_203155`, without the dog).
Left: the pieces with the user's labels, and the map (pieces green = vinyl, red = not; the selected piece ringed;
the dog's path in blue; live dog position when connected). Right: the selected piece's tour photo. With the dog
connected, "Go to it" walks it to the piece for a new photo.*

### Run 15: a 12 x 12 m box, the policy's own checks, close photos decide (2026-12-05)

Runs 10-14 tried to reach other parts of the room (whole-room maps, earlier runs' maps carried over, a new start at
the far end of the aisle). The user stopped that approach ("it has only gotten worse") and asked to combine the
best of the runs so far: the accuracy of runs 1-2, where the distilled policy alone mixed close checks of promising
pieces into exploring, with the newer navigation that rarely gets stuck. Run 15 used:

* **A 12 x 12 m box** around the start (`--extent`, now the default).
* **The distilled policy alone** (`--explore-first` is now off by default). With explore first, checks waited for
  the photo tour, so pieces were confirmed from passing glances (2 of run 9's 4 confirmed pieces were not vinyl).
* **The close photo decides** (`navigation/photo_tour.tour_verdicts`): a piece found in its photo-tour photo is
  confirmed; one photographed but not found is rejected. This replaces the old pipeline's revisit, whose photos
  from 2-3.5 m put pieces 0.5-1.3 m off.
* Kept from the newer runs: the turning rules in narrow places, explore-all, the camera check, the photo tour,
  the review window and the walk back to the start.

Results (`run15_*` in [`media/real_runs/20261205/`](media/real_runs/20261205/labels.md)):

* The search ended at 268.5 s: 37 candidates from 492 sightings; 7 confirmed, 1 unconfirmed, 29 rejected.
  The policy chose close checks of promising tracks while exploring. 3 stuck events, all in one corner near
  (4.3, 1.7); the dog backed out each time.
* The photo tour took 74.5 s: all 7 confirmed pieces found in their photos, 1.15-1.42 m away, 0.10-0.34 m from
  where the map put them. The close photos changed no verdicts.
* **The user labelled all 7 confirmed pieces as vinyl** (walls C0, C1, C5, C6; floor C2, C3, C4) and the one
  unconfirmed piece, C10, as not vinyl: no false confirmations. The user also sent the dog to C10 twice and to C1
  once from the review window.
* The whole run took 11.1 min; the dog walked back to within 0.26 m of its start.

![Run 15: the photo tour](media/real_runs/20261205/run15_photo_tour_sheet.jpg)

*Run 15's photo tour: every confirmed piece, found in its photo (yellow ring). The user labelled all 7 vinyl.*

![Run 15: map](media/real_runs/20261205/run15_map.png)

### Run 16: the same settings again, and orange is not vinyl (2026-12-05)

Run 16 repeated run 15 (same command, the dog walked back to the middle by run 15). Results (`run16_*`):

* The search ended at 182.2 s with no stuck events: 26 candidates from 486 sightings.
* The photo tour took 116.7 s: 7 pieces photographed from 1.19-1.42 m, all 7 found in their photos (0.12-0.55 m
  from where the map put them); C6 went from unconfirmed to confirmed on its photo. 7 confirmed in all.
* **The user labelled 5 of the 7 as vinyl** (C0, C1, C2, C4, C5). **C3 and C6 are not vinyl:** both are the red-orange
  part lying on the floor rail across the aisle (the same object as run 1's false C1). The close photo cannot
  reject it: the detector finds that part in the photo too.
* The whole run took 9.9 min; the dog walked back to within 0.16 m of its start.

**Fix: orange is not vinyl** (`verify.max_hue: 4.5` in `real/real_go2.yaml`, `analysis/verify.decide`). On every
labelled real run (8, 9, 10, 15, 16), each vinyl piece's median hue was -1 to 4; run 16's C3 (6) and C6 (5) and
run 15's C10 (7) were above. A candidate with a median hue above 4.5 is now rejected before anything else.
Applied to runs 15 and 16 it rejects C3, C6 and C10 and keeps every piece the user labelled vinyl. Limits: the
margin is one hue step (run 8's C7, vinyl, had hue 4.0; run 1's false C1, the rail part, also 4.0), and colour does
not catch run 9's false pieces (hue 0-3).

![Run 16: the photo tour](media/real_runs/20261205/run16_photo_tour_sheet.jpg)

*Run 16's photo tour. User's labels: C0, C1, C2, C4 and C5 vinyl; C3 and C6 (the orange part on the floor rail) not.*

### Run 17: the orange rule on the dog (2026-12-05)

Same settings as run 16, plus `verify.max_hue: 4.5`. Results (`run17_*`):

* The search ended at 269.3 s: 24 candidates from 451 sightings. 4 stuck events, all at (3.8, 0.1) near the east
  end; after the fourth the user drove the dog out with the remote and the run carried on.
* **The orange rule rejected 8 candidates** (median hue 6.0-12.0), among them C4, 19 of 22 frames (the orange part
  on the floor rail again, where run 16's C3 and C6 were) and C5 (an orange object under a cabinet):
  `run17_orange_rejected_C4_C5.jpg`.
* The photo tour took 74.4 s: the 4 confirmed pieces were found in their photos (1.11-1.23 m away, 0.24-0.43 m off);
  C6 (unconfirmed) was not found and was rejected.
* **The user labelled all 4 confirmed pieces as vinyl** (C0, C1, C2, C3) and C6 and C7 (unconfirmed) as not vinyl:
  no false confirmations. Fewer pieces than runs 15-16 (7 each): the 4 stuck events took about 2 min of the search.
* The whole run took 8.0 min; the dog walked back to within 0.10 m of its start.

![Run 17: the photo tour](media/real_runs/20261205/run17_photo_tour_sheet.jpg)

![Run 17: candidates rejected as orange](media/real_runs/20261205/run17_orange_rejected_C4_C5.jpg)

*Rejected by the orange rule in run 17: C4 (top, the orange part on the floor rail) and C5 (bottom, an orange
object under a cabinet). Crops from the run's `evidence/` folders.*

### Runs 18-20: new vinyl pieces, and a planner that does not give up when boxed in (2026-12-05)

The user put down new vinyl pieces for runs 18-20. Same settings as run 17.

**Run 18** (`run18_*`): the search ended at 273.3 s, 35 candidates from 835 sightings; the orange rule rejected 13
(among them C7, the orange part on the floor rail). 7 confirmed, 1 probable, 2 unconfirmed. On the way to its
second photo the dog was boxed in at (3.5, 2.15) (front 0.06 m, rear 0.14 m): from there every path planned as
blocked, so the tour skipped the other 10 pieces and the walk back failed ("no path"); the user drove it out.
The user labelled from the search photos: **all 7 confirmed pieces vinyl, 0 false**; C5 (probable) not vinyl;
C9 and C11 (unconfirmed) vinyl, so missed. C10 (confirmed, hue 4.0) was not found in its close photo and was
rejected. 5 stuck events; 7.0 min.

**Fix** (`navigation/planner.CostField`): the robot's cell may sit inside an inflated obstacle zone, so the planner
lets it leave through a 0.35 m escape disk. When that still reaches almost nothing (fewer than 200 cells: boxed in,
for example by someone's legs next to the dog; the map saved at the end of run 18 had 0.51 m clearance there),
the disk widens to 0.6 m, then 0.9 m, and may cross occupied cells. The 10 cm LiDAR guard still stops the dog
before anything it would touch. Test: `tests/test_planner_escape.py`.

**Run 19** was stopped after 3 s: the dog had been carried back to the middle (its odometry still read the run 18
spot), which smears its LiDAR map. After a full power cycle the same command became run 20.

**Run 20** (`run20_*`): the search ended at 210.3 s with 1 stuck event; 39 candidates from 661 sightings; the
orange rule rejected 12. The photo tour (169.5 s) photographed 11 pieces from 0.96-1.41 m; 10 were found in
their photos (0.12-0.65 m off) and C8 was not, so the close photos changed 4 verdicts (C5, C7, C9 up to confirmed;
C8 rejected). C2 was skipped (no reachable spot with a clear view). 11 confirmed in all: **the user labelled 10
as vinyl**; C12 (hue 3.0) is not: orange items in a machine behind glass, red enough to pass the colour rule.
The whole run took 8.1 min; the dog walked back to within 0.09 m of its start.

| Run | Confirmed | User: vinyl / not | Stuck | Minutes | Back at start |
|---|---|---|---|---|---|
| 15 | 7 | 7 / 0 | 3 | 11.1 | 0.26 m |
| 16 | 7 | 5 / 2 (orange rail part) | 0 | 9.9 | 0.16 m |
| 17 | 4 | 4 / 0 | 4 | 8.0 | 0.10 m |
| 18 | 7 | 7 / 0 (tour cut short) | 5 | 7.0 | not reached |
| 20 | 11 | 10 / 1 (orange items behind glass) | 1 | 8.1 | 0.09 m |
| 22 | 11 | 11 / 0 | 4 | 12.3 | 0.19 m |

![Run 20: the photo tour](media/real_runs/20261205/run20_photo_tour_sheet.jpg)

*Run 20's photo tour. User's labels: every piece vinyl except C12 (bottom right of the second-to-last row: orange
items behind glass). C8: not found in its photo (dashed ring), rejected.*

![Run 20: map](media/real_runs/20261205/run20_map.png)

### Runs 21-22: the camera recorded, and the final run (2026-12-05)

For the last run the dog's front camera is recorded for the whole run (`real/camera_recorder.py`, on by default in
`scripts/real_mission.py`, `--no-record` to turn off): a background thread writes the newest WebRTC frame to
`<run>/camera.mp4` 10 times a second, with the run time and the phase in a bar at the top, so the video runs at
real time whatever the mission loop is doing. `shorten()` makes the smaller H.264 copies for the docs and
`stills()` pulls frames for the READMEs.

**Run 21** (`20261205_224737`) was stopped by hand after 37 s: the first recorder started an ffmpeg subprocess
(imageio-ffmpeg) from inside the mission, which hung and wrote no video. The recorder now uses OpenCV's own MPEG-4
writer inside the process, and the file is closed at exit even after an error.

**Run 22, first try** (`20261205_225103`): the video was recorded (224 s), but the dog got stuck 7 times against
the thin legs of a step ladder in the north-east corner, which the LiDAR barely sees; it was stopped with the stop
key at 3.7 min. The user asked for a fresh run 22 from where the dog stood (driven there, not carried).

**Run 22** (`20261205_225554`; files `run22_*`): started at (3.91, 1.44), by the ladder. The search ended at 351.2 s
with 3 stuck events: **50 candidates from 973 sightings**, 12 confirmed, 2 probable, and **20 rejected by the orange
rule**. The photo tour (233.8 s) photographed 11 pieces from 1.04-1.85 m: 8 were found (0.06-0.61 m from where the
map put them), C2, C5 and C12 were not, and C6, C8 and C13 had no reachable spot with a clear view. The close
photos changed 5 verdicts (C0 and C7 up to confirmed; C2, C5, C12 rejected). **11 confirmed in all, and the user
labelled all 11 vinyl**; C2, C5 and C12 not vinyl. 1 more stuck event on the tour; the whole run took 12.3 min and
the dog walked back to within 0.19 m of its start. The camera video: 741 s, 7,411 frames.

The video, a walkthrough by video time, the photo tour through the dog's eyes and the LiDAR maps of every full run:
[Phase 2 README, section 8.3](../README.md#83-the-final-run-on-video-run-22).

![Run 22: the photo tour](media/real_runs/20261205/run22_photo_tour_sheet.jpg)

![Run 22: LiDAR map](media/real_runs/20261205/run22_lidar_map.png)

### Full runs and test runs

The Phase 2 README separates the **full runs** (1, 2, 3, 8, 9, 10, 15, 16, 17, 18, 20, 22: the search went to the
end) from the **test runs** (the dry run, runs 4-7, 11-14, 19, 21 and run 22's first try: an error, a carried dog,
or stuck early), with a summary of each: [section 8.4](../README.md#84-every-full-run-on-the-real-dog),
[section 8.5](../README.md#85-test-runs). `scripts/media/real_runs_media.py` writes the full runs' numbers to
`media/real_runs/20261205/full_runs_summary.json`, plus a LiDAR map per run and a chart.
