# A Unitree Go2 Crime-Scene Investigator: Final Report

**ENG 6010, AI in Robotics: final project** · December 2026

Repository: <https://github.com/CDJ7/Unitree-Dog-Claude-Dog-> (folder `Phase_2_Investigator/`) ·
Presentation: `Phase_2_Investigator/presentation/` (an interactive Python slideshow, section 12) ·
Also as Word (`Final_Report.docx`) and PDF (`Final_Report.pdf`), built from this file

Every number in this report is read from a result file that one of the project's scripts wrote, and the file is
named next to each table. The real-dog labels (which red things were really vinyl) come from the user, who placed
the pieces and labelled every photo in the dog's review window. Earlier, more detailed write-ups of the simulation
stages are [`REPORT.md`](REPORT.md) (Stages A, R and C) and [`docs/crime_mapping.md`](docs/crime_mapping.md) (the
crime-dog mission, run by run).

---

## Abstract

A Unitree Go2 quadruped is put down in a room it has never seen. It maps the room with its LiDAR, finds the
evidence (red vinyl pieces standing in for blood marks, on the floor and on cabinet sides), checks every piece
with a close photo, never comes closer than 10 cm to anything, and walks back to where it started. A person then
labels each photo in a review window.

The work was done simulation first. A MuJoCo crime scene with physically simulated blood spatter (Stage A) gave
ground truth to develop against: bloodstain-pattern analysis on ideal measurements reaches a **1.9°** median
impact-angle error and a **0.12 m** gravity-corrected area of origin. The dog learned to map a room and tag its
zones by itself (Stage R: **4/4** zone goals right, relocalised within 2 cm and 2°) and to search a simulated
scene for stains while keeping off them (Stage C: precision **0.919** / recall **0.973** against same-red
distractors; floor stains walked over in scenario 1 cut from 56/84 to **24/84**). The crime-dog mission then
became one decision loop driven by a small policy **distilled** in a whole-mission simulator: **2.2 min** against
3.7 min for the old explore → patrol → revisit mission, for the same share of pieces found, and **19 of 23**
pieces confirmed with no false ones in three simulated multi-room buildings.

On the real dog (one lab room, 5 Dec 2026), twelve full runs each changed one thing. From run 15 on, **44 of 47**
confirmed pieces were vinyl; with the orange rule (runs 17-22), **32 of 33**. The final run, recorded from start to
finish through the dog's camera, confirmed **11 pieces, all 11 vinyl, with no false confirmations**, in
**12.3 min**, and ended **0.19 m** from its start.

---

## Contents
1. [Introduction](#1-introduction)
2. [How the project was done](#2-how-the-project-was-done)
3. [System overview](#3-system-overview)
4. [Stage A: a simulated crime scene and bloodstain analysis](#4-stage-a-a-simulated-crime-scene-and-bloodstain-analysis)
5. [Stage R: the dog maps the room itself](#5-stage-r-the-dog-maps-the-room-itself)
6. [Stage C: the simulated crime-scene search](#6-stage-c-the-simulated-crime-scene-search)
7. [The crime-dog mission](#7-the-crime-dog-mission)
8. [The mission in simulation](#8-the-mission-in-simulation)
9. [The mission on the real Go2](#9-the-mission-on-the-real-go2)
10. [Discussion: what the real dog taught us](#10-discussion-what-the-real-dog-taught-us)
11. [Limitations and future work](#11-limitations-and-future-work)
12. [Reproducibility and the presentation](#12-reproducibility-and-the-presentation)
13. [References](#13-references)

---

## 1. Introduction

A crime scene has to be documented completely without being changed. Every person who walks through it can
contaminate the evidence: a shoe print in a pool, a smeared drip trail. A quadruped robot can survey the scene
first. It fits through cluttered rooms, it carries a camera and a LiDAR, and it can be made to never step on
evidence. **Bloodstain-pattern analysis (BPA)** then reads the stains: the impact angle from each stain's shape
(width / length = sin α), the direction of travel from its tail, the area of origin by tracing the drops back, and
the mechanism (impact, cast-off, projected, drip, transfer), which constrains what kind of event and weapon the
pattern is *consistent with*.

**The goal of the project** was a Go2 that does the robot's part of this on its own: explore an unknown room,
find the marks, keep off them, photograph each one well enough for a person to judge it, and report where
everything is, first in simulation, then on the real dog.

**Where it started.** Two earlier pieces of work on the same Go2 are reused:
- **Test 1** (`go2_stream/`): the link to the real dog (camera, L1 LiDAR, odometry over Ethernet and DDS), keyboard
  teleop with speed caps, a dead-man and StopMove on exit.
- **Test 2** (`Test2/`, frozen): a MuJoCo crime scene with a recorded dataset (36 runs, 17,123 labelled frames), a
  ResNet18 zone classifier (0.882 test accuracy in simulation, 0.814 on a held-out real lab session), a PPO
  evidence-search policy, and the Wi-Fi (WebRTC) link to the dog that the final missions use (numbers:
  `Test2/README.md`).

**What is new here:** the spatter physics and BPA (Stage A), the dog's own zone map (Stage R), a full simulated
search with keep-out, close-ups and a scene report (Stage C), and the crime-dog mission that ran on the real dog
(sections 7-9).

---

## 2. How the project was done

The project followed one rule throughout: **build and measure in simulation, run the real dog's code path against
the simulator, then take it to the dog, and change one thing per real run.**

| When (2026) | Stage | What was built and measured |
|---|---|---|
| Oct | **A** | Spatter physics in the MuJoCo houses, 5 hand-made scenarios, exploration and inspection, BPA and a mechanism classifier on ideal measurements |
| 17-18 Nov | **R** | The real dog behind the simulator's interface (`real_robot/session.py`); the dog maps a room and tags zones; relocalisation; go-to-zone |
| 18-26 Nov | **C** | A CPU stain detector, the evidence map, keep-out, close-up tour, stain measurement and a scene report; two wedging bugs in the safety layer found and fixed in the full missions |
| 1-2 Dec | Mission | Points-of-interest map and crime-path reconstruction; a GPU stain U-Net; first real-dog runs over Wi-Fi with a 10 cm LiDAR guard; camera calibration on the real floor |
| 2-3 Dec | Mission | One decision loop with a **distilled policy**; object tracks; three **multi-room buildings**; the wall-piece fixes |
| 5 Dec | Real dog | **22 runs in one day**: 12 full runs and 13 short test runs, each changing one setting; run 22 recorded on video |

**Ways of working that mattered:**
- **One stack, two robots.** Navigation, mapping and the mission talk to a *session* object, either the simulator
  or the real dog. So every real-dog feature was first run through the simulator with the dog's own limits (its
  footprint, speeds, 10 cm guard and camera model).
- **Every number from a file.** Each script writes its results (`report.json`, `result.json`, `verification.json`,
  `labels.json`, logs); documents and slides quote those files, never typed-in numbers. The real-dog runs keep
  their logs, maps, photos and labels in `docs/media/real_runs/20261205/`.
- **Fix what the data shows.** Most changes came from looking at a failure's photos, maps or video: two floor
  pieces merged into one blob, an orange rail part confirmed twice, the dog boxed in on the photo tour, a step
  ladder's thin legs. Section 9.3 lists what each real run changed.
- **Safety first on the real dog.** Nothing moved it without someone holding the remote. A stop key, the remote or a
  teleop key ends any run at once and saves everything so far; the 10 cm guard checks every motion command.

---

## 3. System overview

| Part | Folder | What it does |
|---|---|---|
| Simulator | `sim_env/` | syswonder's MuJoCo Go2 simulator in-process (gait, MID-360 LiDAR, IMU, RGB-D camera, houses 185 and 186), our spatter physics, scenarios, event playback, three generated buildings |
| Navigation | `navigation/` | 5 cm LiDAR occupancy grid, frontiers, minimum-cost planner, pure pursuit, safety layer and escape moves, keep-out, close-up and photo tours, the mission policy (`mission_policy.py`, `rl/`) |
| Mapping | `mapping/` | Zone map, mapper, relocalisation by scan matching, evidence map |
| Perception | `perception/` | Zone classifier (Test 2's ResNet18), stain detector (random forest), red-vinyl detector (`poi_detector.py`), stain U-Net |
| Analysis | `analysis/` | BPA, mechanism classifier, scene report; object tracks, verification, review window, LiDAR map |
| Real dog | `real/`, `real_robot/` | The Go2 behind the simulator's interface: Wi-Fi mission session with the 10 cm guard (`real/go2_session.py`), camera recorder; Ethernet session for Stage R |
| Scripts | `scripts/` | One script per task, e.g. `investigate.py` (Stage C), `building_missions.py`, `real_mission.py`, `review_gui.py` |

The mission pipeline on the real dog (the slideshow's slide 3, `presentation/screenshots/slide_03.png`):

![Mission pipeline](presentation/screenshots/slide_03.png)

*Figure 1: one loop on the real dog: the camera and LiDAR feed the detector, tracks and map; the distilled policy
picks the next option; every move passes the 10 cm guard; when the policy stops, the verification, photo tour,
review window and walk back follow.*

---

## 4. Stage A: a simulated crime scene and bloodstain analysis

**The simulator.** Droplets are launched from an origin by a mechanism (impact, cast-off, projected, drip or
transfer), fly under gravity and quadratic drag, and every flight step is ray-cast against the visible scene, so
stains land on the real walls, floors and furniture. Each stain is a flat ellipsoid with the ground-truth width,
length (W/L = sin α) and direction, plus tails and satellites. Tests check landing within 1 mm and 0.5° of an
analytic reference, and rendered stains satisfying W/L = sin α within 0.03 between 20° and 70°.

Five hand-made scenarios (a living-room impact with cast-off, a projected pattern with a drip trail, a fall in a
bedroom, two cast-off swings onto a bed, a bat in a simple room) each include mannequins, obstacles, and three red
distractors (a towel, mug, cushion or book) that are not blood. The dog explored all five with no collisions
(`docs/stage_a_checklist.md`).

![Scenario 1](docs/media/a3_s1_living_room_blunt.jpg)

*Figure 2: scenario 1, the scene, the spatter and its ground truth (`docs/media/a3_s1_living_room_blunt.jpg`).*

**Bloodstain analysis on ideal measurements** (no robot, no camera; `evaluation/results/bpa_eval.json`,
`mechanism_classifier.json`):

| Measure | Result |
|---|---|
| Impact angle error, median / 90th percentile (2,341 stains, 34 scenarios) | **1.9°** / 6.5° |
| Travel direction error, median; reversed | 0.6°; 1.7 % |
| Area of origin, straight lines, median (33 events) | 0.70 m |
| Area of origin, gravity-corrected, median (90th percentile) | **0.12 m** (0.95 m) |
| Mechanism classifier, test accuracy (250 groups) | **0.94** |

Straight-line ("string") methods over-estimate the height; tracing drops back along ballistic curves corrects most
of it. These are upper bounds: the camera's resolution and viewing distance limit what the robot can measure.

![Impact-angle error](evaluation/results/angle_error.png)

*Figure 3: impact-angle error per stain and direction error, on ideal measurements of 2,341 simulated stains
(`evaluation/results/angle_error.png`).*

---

## 5. Stage R: the dog maps the room itself

In Test 2 the camera classifier showed the zone the dog *faced*, not where it *stood* (open-area accuracy 0.24
facing one way, 0.90 facing another). Stage R moves the decision onto a map: the dog explores with its LiDAR, turns a
full circle at stops about 1 m apart, and every place on its map collects the classifier's votes from all the
directions it was seen from. A flood fill labels the free space; relocalisation matches one look-around to the saved
map by FFT scan matching.

| Unseen house-185 scene r1854 (`docs/media/stage_r/*.json`) | Result |
|---|---|
| Mapping: robot time / path / look-arounds | 323 s / 35.7 m / 13 |
| Zone goal points in the right zone | **4/4** |
| Map cells in the right zone | 0.667 (victim area 0.954, desk 0.813, bed 0.615, lounge 0.603; the bathroom was never entered) |
| Go to zone, simulator frame | **4/4** arrived, 0 collisions |
| Real-robot code path, odometry offset by 40° / 2.5 m | relocalised within 2 cm and 2° (score 0.99), then **2/2** arrived |

![Stage R zone map](docs/media/stage_r/sim_r1854_zone_map.png)

*Figure 4: the dog's own map of r1854: obstacles black, zones in colour, its path in blue
(`docs/media/stage_r/sim_r1854_zone_map.png`).*

Two lessons shaped the method: frontiers alone end early (the LiDAR sees a room from a few spots), so a coverage
phase of look-arounds fills the map; and coverage keeps the normal planning radius, because the tight radius wedged
the dog in a gap (cell accuracy 0.553, `sim_r1854_tight_radius_report.json`). The Stage R tools for the real dog
(Ethernet session, sensor check, mapping, go-to-zone, a ready map of Room 101 with drawn zones) are built and
tested against the simulator; the real-dog missions in section 9 used the Wi-Fi link instead.

---

## 6. Stage C: the simulated crime-scene search

One command (`scripts/investigate.py`) explores, detects stains every second on 720p frames, keeps off floor
evidence, takes close-ups of every confirmed cluster, measures every stain and writes a scene report.

**Stain detector.** A red mask finds candidate regions; shape, colour and geometry features feed a random forest
(CPU only). Colour alone is not enough: the distractors are the same red as blood. Test on the 5 hand-made
scenarios (`docs/media/stage_c/detector_metrics.json`):

| | With depth | Image only (real-dog case) |
|---|---|---|
| Region precision / recall | 0.919 / 0.973 | 0.920 / 0.923 |
| Red distractors called a stain | 4.8 % | 5.8 % |

![Detector examples](docs/media/stage_c/detector_examples.jpg)

*Figure 5: test-scene views: regions judged stain (red, with probability) and rejected (grey); the red book on the side
table is rejected (`docs/media/stage_c/detector_examples.jpg`).*

**Keep-out.** Confirmed floor evidence becomes a cost in the planner (not a wall, so a doorway covered by a drip
trail stays passable). Scenario 1, the same mission with and without it (`s1_report_keepout.json`,
`s1_report_no_keepout.json`): floor stains walked over **24/84** (20 after the dog had found them) against 56/84 (52).

**Close-ups and analysis.** The original mechanism classifier, trained on ideal measurements, called scenario 1's
impact "projected": close-ups miss the small round stains at a pattern's edges. Retraining on stain groups measured
from *simulated close-ups* fixed it: test accuracy **0.967** against 0.700 (`mechanism_simclose.json`).

| Full mission (`missions_simclose.json`, `s4_report.json`, `s5_report.json`) | S1 | S2 | S3 | S4 | S5 |
|---|---|---|---|---|---|
| Clusters found | 5/7 | 3/4 | 4/6 | 1/19 | 4/6 |
| Distractors flagged | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 |
| Mechanism right | 2/2 | 1/1 | 1/1 | – | 1/1 |
| Area-of-origin error | 0.42 m | 0.62 m | 0.68 m | – | 0.40 m |

S4's cast-off lies on a bed top, above the dog's camera: no distance or angle can see it.

![Evidence map](docs/media/stage_c/s1_evidence_map.png)

*Figure 6: scenario 1 as the dog mapped it: confirmed evidence (red), keep-out (pink), ground-truth clusters (grey
circles) (`docs/media/stage_c/s1_evidence_map.png`).*

**What Stage C taught the rest of the project:** both components that failed (the detector at the navigation
camera's 320×240, and the classifier trained on ideal data) worked once they were trained on data taken *the way the
robot takes it*. And the Go2's own camera is far too coarse for droplet-level analysis, which is why the real-dog
mission uses red vinyl pieces and judges them by close photos, not by stain shapes.

---

## 7. The crime-dog mission

**The task.** The dog is put down in a room it has never seen. It must map the room by itself, find every piece of
red vinyl or tape on the floor and on cabinet sides, photograph each one from close up, decide which red things are
really vinyl and which are just red or orange objects, avoid everything, and walk back to where it started. Nothing
about the room or the pieces is given in advance.

| Step | What happens | Code |
|---|---|---|
| Connect | WebRTC over the lab's Wi-Fi: camera, LiDAR voxel map, odometry | `real/go2_session.py`, Test 2's `real_go2/sources.py` |
| Safety | The dog's own obstacle avoidance is switched off (it fights the planner in narrow aisles) and a **10 cm guard** checks every motion command against the latest LiDAR points; avoidance is switched back on at the end, even after a crash or the stop key | `real/go2_session.py` |
| Map | The LiDAR voxel map becomes a planar scan and a 5 cm log-odds grid; the search stays in a **12 x 12 m box** around the start | `navigation/occupancy.py` |
| Detect | Colour rules for red regions on the floor and walls within 2.5 m, on 960 x 540 frames; placed in the world with the calibrated floor plane (86.5° field of view, pitch −1.3°, 7.7 cm median floor error) or the map's walls | `perception/poi_detector.py`, `scripts/calibrate_camera.py` |
| Track | Sightings grouped into object tracks; a photo's position error grows with range, so close photos decide where a piece is | `analysis/tracks.py` |
| Decide | At every decision: up to 6 frontiers, 4 camera viewpoints, 4 check spots near a promising track, or stop; the **distilled policy** picks one | `navigation/mission_policy.py` |
| Verify | Candidates get photos, viewpoints, hit ratio, size, colour and vinyl similarity; **orange rule**: a median hue above 4.5 is rejected first | `analysis/verify.py` |
| Photo tour | The dog walks to about 1-1.5 m from each piece and takes a photo: **found in it, confirmed; not found, rejected** | `navigation/photo_tour.py` |
| Review | A window with every piece's photo, the map and the dog's live position; the user labels each one and can send the dog back for a new photo | `analysis/review_gui.py` |
| Walk back and record | The dog plans a path back to its start; the camera is recorded for the whole run | `scripts/real_mission.py`, `real/camera_recorder.py` |

**Why colour rules and not the stain U-Net on the real dog.** The U-Net was trained on simulated blood and does not
see the vinyl. The colour rules do, once the "vivid red = dyed object" rule is off (vinyl is vivid red). Glossy vinyl
reflects the ceiling lights at grazing angles, so a piece only counts as "in view" within 1.8 m.

---

## 8. The mission in simulation

### 8.1 One decision loop, distilled

The first real runs went explore → camera patrol → revisit, one phase after another, and were slow (one took
14.5 min). The mission became one loop in which a policy picks the next option. The policy was **distilled** in
`navigation/rl/mission_env.py`, a fast 2-D whole-mission simulator built on the real map, coverage and tracker code:
a *teacher* that knows where the tape is tries every option and completes the mission, and the *student*, which sees
only what the dog sees (12 option and 8 global features), learns the teacher's choice with DAgger-style roll-ins.

| 200 held-out missions (`docs/media/mission_policy/distill_v1_results.json`) | Score | Tape confirmed | False confirmed | Mission time |
|---|---|---|---|---|
| Old: explore → patrol → revisit | 17.3 | 59.5 % | 0.53 | 3.7 min |
| Tuned heuristic | 17.0 | 54.5 % | 0.465 | 2.8 min |
| **Distilled policy** (`weights/mission_policy.pt`) | **20.2** | 58.5 % | **0.46** | **2.2 min** |
| Teacher (knows the truth; 60 missions) | 27.7 | 73.7 % | 0.35 | 2.6 min |

The distilled policy finishes about 40 % faster than the old mission for the same share of tape confirmed, with
fewer false confirmations. Larger networks overfit, and adding the tuned heuristic to the teacher did not help
(`docs/crime_mapping.md`).

### 8.2 Three multi-room buildings

Three generated buildings (`sim_env/buildings.py`), each several rooms joined by 1 m doorways, with 9 x 9 cm and
30 x 5 cm red vinyl pieces on floors and walls in every room, plus red objects that are not vinyl (a bath mat, toy
box, extinguisher, toolbox, bucket, mugs, books). Each run is the **real dog's code path** against the simulator:
the 10 cm guard, footprint and speeds, the detector, the tracks, the distilled policy and the photo-based
verification.

![The three buildings](docs/media/buildings_overview.jpg)

*Figure 7: the three generated buildings: apartment, office floor and warehouse, with the red vinyl pieces and the red
objects that are not vinyl (`docs/media/buildings_overview.jpg`).*

| Building (`docs/media/buildings/summary.json`) | Vinyl confirmed | Wall pieces | False confirmed | Floor mapped | Mission | Collisions |
|---|---|---|---|---|---|---|
| Apartment (10 x 7 m, 5 rooms) | **8/8** | 3/3 | 0 | 98 % | 8.0 min | 0 |
| Office floor (14 x 8 m, corridor + 6 rooms) | 5/8 | 0/2 | 0 | 83 % | 4.5 min | 0 |
| Warehouse (12 x 9 m, rack aisles, lab, office) | 6/7 | 2/2 | 0 | 98 % | 10.0 min (limit) | 0 |

In total **19 of 23** pieces confirmed (floor 14/16, wall 5/7), placed within 0-2 cm on the floor and 4-6 cm on
walls. Wall pieces were 0/7 at first; the fixes (wall depth from the map instead of the floor plane, guards against
detections through doorways, rejecting candidates unlike vinyl overall, line-of-sight check spots) all apply to the
real dog too. Each building's mission is on video (`docs/media/buildings_s*_mission.mp4`).

![Apartment 3-D LiDAR map](docs/media/buildings_s6_lidar3d.png)

*Figure 8: the apartment's 3-D LiDAR map from its mission, points coloured by height, with the points of interest and the
true pieces (`docs/media/buildings_s6_lidar3d.png`).*

![Office mission](docs/media/buildings_s7_office_mission_stills.jpg)

*Figure 9: four moments of the office mission: the dog from above, its camera and its live map
(`docs/media/buildings_s7_office_mission_stills.jpg`).*

---

## 9. The mission on the real Go2

All real runs were on 5 Dec 2026 in one lab room of about 12 x 10 m with rows of cabinets, the dog on the lab's
Wi-Fi and someone standing by with the remote. The user placed 12 red vinyl pieces (7 on cabinet sides, 5 on the
floor) for runs 1-17 and new pieces for runs 18-22.

### 9.1 Every full run

| Run (`docs/media/real_runs/20261205/full_runs_summary.json`) | What was new | Candidates / sightings | Confirmed | User: vinyl / not | Floor mapped | Run | Back at start |
|---|---|---|---|---|---|---|---|
| 1 | 8 x 8 m box; distilled policy, 10 cm guard | 28 / 281 | 2 | 1 / 1 | - | 2.1 min | - |
| 2 | 12 x 10 m box | 26 / 368 | 6 | 6 / 0 | - | 1.7 min | - |
| 3 | explore everything reachable | 28 / 306 | 5 | not labelled | 19.4 m² | 4.1 min | - |
| 8 | + wall sweep, photo tour | 35 / 820 | 7 | 4 / 1 (2 not labelled) | 14.1 m² | 4.5 min | 1.93 m |
| 9 | whole room, explore first, camera check, review window | 16 / 253 | 4 | 2 / 2 | 24.1 m² | 5.6 min | 0.18 m |
| 10 | as run 9 | 19 / 319 | 2 | 2 / 0 | 29.2 m² | 3.9 min | 0.30 m |
| **15** | **12 x 12 m box, policy alone, close photos decide** | 37 / 492 | 7 | **7 / 0** | 50.8 m² | 11.1 min | 0.26 m |
| 16 | as run 15 | 26 / 486 | 7 | 5 / 2 | 51.6 m² | 9.9 min | 0.16 m |
| 17 | + orange rule | 24 / 451 | 4 | **4 / 0** | 43.0 m² | 8.0 min | 0.10 m |
| 18 | new vinyl pieces | 35 / 835 | 7 | **7 / 0** | 52.7 m² | 7.0 min | not reached |
| 20 | + planner escape when boxed in | 39 / 661 | 11 | 10 / 1 | 49.7 m² | 8.1 min | 0.09 m |
| **22** | **+ camera recording (final run)** | 50 / 973 | **11** | **11 / 0** | **58.9 m²** | 12.3 min | 0.19 m |

Runs 1-2 have no review window; their labels are the user's notes in `labels.md`. From run 15 on (the final
settings), **44 of 47** confirmed pieces were vinyl; with the orange rule (runs 17-22), **32 of 33**.

![Confirmed pieces per run](docs/media/real_runs/20261205/full_runs_chart.png)

*Figure 10: confirmed pieces per full run by the user's labels (green vinyl, red not vinyl) and each run's length
(`docs/media/real_runs/20261205/full_runs_chart.png`).*

![Every full run's LiDAR map](docs/media/real_runs/20261205/full_runs_maps.jpg)

*Figure 11: the LiDAR maps of runs 3, 8, 9, 10, 15, 16, 17, 18, 20 and 22, each with the dog's path and its confirmed
pieces (green = vinyl, red = not vinyl). From run 15 the 12 x 12 m box opened the whole aisle
(`docs/media/real_runs/20261205/full_runs_maps.jpg`).*

### 9.2 The final run, on video (run 22)

Run 22 is the last run of the day, the first recorded from the dog's own camera from start to finish, and the best:
**11 pieces confirmed, the user labelled all 11 vinyl, no false confirmations, and every piece the user labelled
vinyl was confirmed.** The whole run is on YouTube: <https://youtu.be/3Uly4_MtCnQ>. In the repository: `run22_camera_4x.mp4` (3 min) and
`run22_camera_realtime.mp4` (12.4 min).

| Video time (`run22_mission.log`) | Phase | What the dog does |
|---|---|---|
| 0:00 | start | Connects, waits for the LiDAR map (56,747 points), loads the detector |
| 0:09 | mission | The search: frontiers, viewpoints and close checks; 3 stuck events, each time it backs off and picks another goal |
| 5:51 | photo tour | 50 candidates from 973 sightings; the orange rule has rejected 20; one close photo per piece, 1.0-1.9 m away |
| 9:45 | review | The user labels every piece and sends the dog back to two of them for second photos |
| 11:50 | return | The dog walks back to its start |
| 12:20 | done | Back within **0.19 m** of the start; built-in avoidance back on |

**The close photo decides.** It changed 5 verdicts: two probable pieces were found and became confirmed; three
pieces confirmed during the search were not in their close photos and became rejected, and the user labelled all
three not vinyl. Three pieces had no reachable spot with a clear view, kept their verdict from the search, and were
vinyl (`run22_verification.json`, `run22_photo_tour.json`, `run22_labels.json`).

![Run 22 photo tour](docs/media/real_runs/20261205/run22_photo_tour_sheet.jpg)

*Figure 12: run 22's photo tour: every confirmed piece found again in its close photo (yellow ring), and the three
rejected because they were not in their close photos (red dashed ring)
(`docs/media/real_runs/20261205/run22_photo_tour_sheet.jpg`).*

![Run 22 LiDAR map](docs/media/real_runs/20261205/run22_lidar_map.png)

*Figure 13: run 22's LiDAR map: 72.5 m of path, 58.9 m² of free floor mapped, the start and the confirmed pieces
(`docs/media/real_runs/20261205/run22_lidar_map.png`).*

![Run 22 video stills](docs/media/real_runs/20261205/run22_video_stills.jpg)

*Figure 14: eight moments of run 22 from its video: the search, the photo tour, the review and the walk back
(`docs/media/real_runs/20261205/run22_video_stills.jpg`).*

### 9.3 What each run changed

| After run | What went wrong or was learned | Change |
|---|---|---|
| 1 | Two floor pieces side by side merged and were rejected; a red-orange rail part was confirmed; 2 pieces outside the box | Split floor regions made of separate parts; bigger box |
| 2 | 6 of 6 confirmed were vinyl, but the dog only covered the aisle between two cabinet rows | Runs 3-14 tried to reach the rest of the room |
| 3-8 | A wall sweep and fixed boxes did not get past the cabinets; many stuck events | Whole-room map, explore first, camera check, photo tour, review window, walk back |
| 9-10 | Exploring first confirmed pieces from passing glances (run 9: 2 of 4 not vinyl) | Kept the photo tour and review window |
| 11-14 | Carrying earlier maps over made it worse | **12 x 12 m box, the policy alone, the close photo decides** |
| 15 | **First fully successful run:** 7 of 7 vinyl | Kept as the standard settings |
| 16 | An orange rail part confirmed (it is in its close photo too) | **Orange rule:** median hue above 4.5 rejected (every labelled vinyl piece had hue −1 to 4) |
| 17 | The orange rule rejected 8 candidates; 4 of 4 confirmed vinyl | Kept |
| 18 | Boxed in on the photo tour: every path planned as blocked | **Planner escape:** the start's escape disk widens from 0.35 to 0.6 and 0.9 m when almost nothing is reachable |
| 20 | 10 of 11 vinyl; orange items behind glass (hue 3) passed | Not changed (one hue step of margin) |
| 22 | 11 of 11 vinyl, on video | The final run |

The 13 short test runs (a sensor-only dry run, runs stopped by hand, a link that timed out, two runs ended because
the dog had been carried, a recorder that hung) are listed with what each taught in the README, section 8.5.

---

## 10. Discussion: what the real dog taught us

- **The close photo is the best judge.** A piece seen from 2-3.5 m while exploring can be placed 0.5-1.3 m off and
  looks faded; a photo from about 1.2 m either shows it or not. From run 15 on, every piece the photo tour did not
  find, and the user labelled, was not vinyl.
- **Mixing checks into exploring beats exploring first.** Exploring first mapped faster but confirmed pieces from
  passing glances (run 9). The distilled policy's close checks along the way avoided that.
- **Colour still matters.** The lab has orange parts red enough for a simple red test; the orange rule removed 8-20
  candidates per run from run 17 on. Orange behind glass (hue 3) still slipped through once.
- **Thin things are hard for the LiDAR.** Most stuck events were next to a step ladder, chair legs or people's legs.
  The dog backs off and picks another goal; the wider escape keeps it from giving up when boxed in.
- **Never carry the dog.** Its odometry keeps counting from where it was; a carried dog starts with the wrong pose
  and smears the map (runs 14 and 19).
- **Simulation first paid off.** The guard, the tracks, the distilled policy and the wall-piece fixes were all
  built and tested in the simulated buildings, through the real dog's code path, before the lab day.
- **Record everything.** The camera video showed at once that the step ladder caused the stuck events; every number
  in this report traces back to a run's own files.

---

## 11. Limitations and future work

- **One room, one day.** All real runs were in one lab room on one day, with the user's labels as ground truth; the
  pieces' true positions were not measured with a tape, so positions are judged from the photos.
- **Colour, not shape, separates vinyl from clutter.** The orange rule has one hue step of margin (a vinyl piece has
  had hue 4.0; orange behind glass had 3.0).
- **Pieces with no clear view** are skipped by the photo tour and keep the search's verdict (3 in run 22).
- **Thin obstacles** cause most stuck events (about 15 s each).
- **The search box follows the odometry axes**, and the odometry restarts at each power cycle.
- **No bloodstain analysis on the real dog.** The Go2's camera resolves about 2 mm per pixel at 1 m, against droplets
  of 1-5 mm; the BPA of Stages A and C needs a sharper close-up camera.
- **Simulation realism.** Stains are geometry with ideal colour; the houses have no ceilings; the simulated LiDAR is a
  MID-360, not the L1.

**Next steps:** real stain prints and a learned detector trained on the dog's own photos (the data plan in
`real_robot/DATA_COLLECTION.md`); tape-measured ground truth for position errors; a second room and day; a
higher-resolution close-up camera for real BPA; the Stage R zone tools (Room 101 map and zones) on the real dog.

---

## 12. Reproducibility and the presentation

**Software:** Python 3.10+, MuJoCo 3.3.7, scikit-learn, PyTorch; tests: `python -m pytest -q` in
`Phase_2_Investigator/`.

```bash
python evaluation/run_bpa_eval.py                       # section 4
python scripts/map_zones.py --random 1854 --video       # section 5
python scripts/investigate.py --scenario 1              # section 6
python scripts/building_missions.py --jobs 3            # section 8.2
python scripts/real_mission.py --ip 192.168.0.10 --photo-tour 420   # section 9 (the real dog; someone with the remote)
python scripts/review_gui.py outputs/real_mission/<run> # the review window again, without the dog
python scripts/media/real_runs_media.py                 # the real runs' summary, maps and chart
```

The real runs' full camera videos and the model weights (`weights/*.pt`) are on the lab laptop; the result files,
photos, maps, logs and the 4x / real-time videos of run 22 are in `docs/media/`.

**The presentation** is an interactive Python slideshow (pygame-ce, the same engine as the Reading 6 and 7 decks in
the ENG6010 repository), with 14 slides for about 12 minutes. Every number on it is read at start-up from the result
files above (`presentation/data.py`). The mission videos play inside the slides, and clicking a video opens the real
MP4 in the computer's video player.

```bash
cd Phase_2_Investigator/presentation
./run_presentation.sh                  # Linux: sets up .venv the first time, then fullscreen
run_presentation.bat                   # Windows: the same, double-click
python interactive_presentation.py     # windowed (needs numpy, pygame-ce, Pillow)
```

---

## 13. References

1. E. Todorov, T. Erez, Y. Tassa, "MuJoCo: A physics engine for model-based control", IROS 2012.
2. syswonder, *robot-unitree-go2-mujoco* (simulator, Go2 model, houses). <https://github.com/syswonder/robot-unitree-go2-mujoco>
3. Unitree Robotics, *unitree_sdk2_python*. <https://github.com/unitreerobotics/unitree_sdk2_python>
4. T. Bevel, R. M. Gardner, *Bloodstain Pattern Analysis with an Introduction to Crime Scene Reconstruction*, 3rd ed., CRC Press, 2008.
5. L. Breiman, "Random Forests", Machine Learning 45, 2001.
6. J. H. Friedman, "Greedy function approximation: a gradient boosting machine", Annals of Statistics 29(5), 2001.
7. K. He, X. Zhang, S. Ren, J. Sun, "Deep Residual Learning for Image Recognition", CVPR 2016.
8. S. Thrun, W. Burgard, D. Fox, *Probabilistic Robotics*, MIT Press, 2005.
9. S. Ross, G. Gordon, D. Bagnell, "A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning" (DAgger), AISTATS 2011.
10. T. Cheng et al., "YOLO-World: Real-Time Open-Vocabulary Object Detection", CVPR 2024.
11. S. Fujimoto et al., "For SALE: State-Action Representation Learning for Deep Reinforcement Learning" (TD7), NeurIPS 2023.
12. O. Ronneberger, P. Fischer, T. Brox, "U-Net: Convolutional Networks for Biomedical Image Segmentation", MICCAI 2015.
