# ENG 6010 Phase 2: a Unitree Go2 crime-scene investigator

A Unitree Go2 searches a room for bloodstains, keeps off them, photographs them, and writes a report of
what the patterns suggest. It works in a MuJoCo model of furnished houses with physically simulated blood
spatter (non-graphic red stains; people appear only as simple mannequins). The same navigation stack is
connected to the real dog.

The project has three stages:
- **Stage A, the simulated crime scene:** spatter physics, scenarios, exploration and inspection.
- **Stage R, the dog maps the room itself:** LiDAR exploration, and zone tags from the camera.
- **Stage C, the crime-scene search:** a stain detector, an evidence map, keep-out, close-ups and the
  stain analysis.

**Every number in this document is read from a result file that a script in this folder wrote.** The
file is named next to each table, and the command that produces it is in [section 3](#3-setup-and-reproduction).
Everything in sections 4–7 runs **in simulation**. The crime-dog mission (red vinyl search) **has run on the
real dog**: run 15 (5 Dec 2026) was the first fully successful one, 7 of 7 confirmed pieces red vinyl, 0 false
([Crime-dog mapping](#real-dog-run-15-the-first-fully-successful-run)). The zone-mapping software of section 8
is tested against the simulator.

| Document | What it is for |
|---|---|
| [`REPORT.md`](REPORT.md) / [`Phase2_Report.pdf`](Phase2_Report.pdf) (19 pages) | The full technical report: methods, results, discussion |
| [`LAB_PLAN.md`](LAB_PLAN.md) | **In the lab with the real dog today? Start here.** The step-by-step session walkthrough |
| [`real_robot/LAB.md`](real_robot/LAB.md) | **Collecting data?** The hands-on walkthrough of every data session (Session 0 needs no stain prints) |
| [`real_robot/DATA_COLLECTION.md`](real_robot/DATA_COLLECTION.md) | The plan for all real-dog data: sessions, prints, ground truth, Roboflow labelling |
| [`real_robot/README.md`](real_robot/README.md) | The real-dog commands: setup, connection, mapping, go-to-zone, troubleshooting |
| [`docs/STATUS.md`](docs/STATUS.md) | Where everything stands, what comes next, lessons learned |
| [`docs/real_robot_plan.md`](docs/real_robot_plan.md) | The step plan R0–R7 and C1–C6 |

![The dog's own zone map](docs/media/stage_r/sim_r1854_zone_map.png)

*The Go2's own map of an unseen house-185 scene (r1854), built with no labels: obstacles black, zones in
colour (darker = more camera votes), its path in blue, and each zone's goal point.
Video: [`sim_r1854_map_building.mp4`](docs/media/stage_r/sim_r1854_map_building.mp4).*

**Results at a glance (simulation)**

| | Result | Details |
|---|---|---|
| **Stage A** simulated crime scene | Stains have W/L = sin α within 0.03 (20°–70°); 5 hand-made scenarios; the dog explores all five with **0 collisions** | [section 4](#4-stage-a-the-simulated-crime-scene) |
| **BPA** on ideal measurements | Impact angle **1.9°** median error; gravity-corrected area of origin **0.12 m** median (straight lines: 0.70 m); mechanism classifier **0.94** | [section 5](#5-bloodstain-analysis-on-ideal-measurements) |
| **Stage R** the dog maps the room | All **4/4** zone goal points in the right zone, 0 collisions; go-to-zone **4/4**; after a 40° / 2.5 m odometry offset, relocalised within 2 cm and 2°, then **2/2** | [section 6](#6-stage-r-the-dog-maps-the-room-and-tags-its-zones) |
| **Stage C** stain detector | CPU only: precision **0.919**, recall **0.973**; 4.8 % of same-red distractors flagged | [section 7.1](#71-stain-detector-c2) |
| **Stage C** keep-out | Floor stains walked over in scenario 1: **24/84** with keep-out, 56/84 without | [section 7.3](#73-keep-out-c4) |
| **Stage C** full mission | 0 of 15 distractors flagged, 0 collisions; mechanism right in **5/5** analysed groups; area of origin **0.40–0.68 m** from the truth | [section 7.5](#75-the-full-mission-on-all-five-scenarios) |
| **Crime-dog mission, real Go2** (run 15) | 12 x 12 m box: **7/7** confirmed pieces were red vinyl (user's labels), **0 false**; each found again in its close photo; 11.1 min, back at the start within 0.26 m | [Run 15](#real-dog-run-15-the-first-fully-successful-run) |
| **Crime-dog mission** (red vinyl, sim) | Distilled mission policy: **2.2 min** vs 3.7 min for explore -> patrol -> revisit, same share of pieces confirmed (200 held-out missions). Three multi-room buildings: **19/23** pieces confirmed (wall pieces 5/7, floor 14/16), 0 false confirmations, 0 collisions, 4.5-10 min | [Crime-dog mapping](#crime-dog-mapping-points-of-interest-and-the-crime-path) |

---

## Contents
1. [Background and motivation](#1-background-and-motivation)
2. [System overview](#2-system-overview)
3. [Setup and reproduction](#3-setup-and-reproduction)
4. [Stage A: the simulated crime scene](#4-stage-a-the-simulated-crime-scene)
5. [Bloodstain analysis on ideal measurements](#5-bloodstain-analysis-on-ideal-measurements)
6. [Stage R: the dog maps the room and tags its zones](#6-stage-r-the-dog-maps-the-room-and-tags-its-zones)
7. [Stage C: the crime-scene search](#7-stage-c-the-crime-scene-search)
8. [The real dog: what is ready, and the data plan](#8-the-real-dog-what-is-ready-and-the-data-plan)
9. [Limitations and future work](#9-limitations-and-future-work)
10. [How Phase 2 builds on Test 1 and Test 2](#10-how-phase-2-builds-on-test-1-and-test-2)
11. [Repository layout and what is not in git](#11-repository-layout-and-what-is-not-in-git)
12. [References](#12-references)

---

## 1. Background and motivation

A crime scene has to be documented completely without being changed. Every person who walks through it
risks contaminating the evidence: a shoe print in a pool, a smeared drip trail. A quadruped robot can
survey the scene first:
- it fits through cluttered rooms;
- it carries a camera and a LiDAR;
- it can be made to **never step on evidence**.

**Bloodstain pattern analysis (BPA)** then reads the stains:
- the **impact angle** from each stain's shape: an elliptical stain has width / length = sin α;
- the **direction of travel** from its tail;
- the **area of origin**, by tracing the drops back;
- the **mechanism** (impact, cast-off, projected, drip, transfer). The mechanism constrains what kind of
  event, and what weapon category, the pattern is *consistent with*. The analysis never claims more than
  that.

**Phase 2 builds the whole chain on the Unitree Go2:** a simulated crime scene to develop and score
against (Stage A), a robot that maps the room on its own (Stage R), and a search that finds, protects,
photographs and analyses the evidence using only the robot's own sensors (Stage C). It continues Test 1
(the real-dog software) and Test 2 (the zone classifier), which are finished; section 10 says what is
reused.

---

## 2. System overview

```mermaid
flowchart LR
  subgraph SIMR[Simulator, sim_env/]
    SC[Scenario YAML<br/>or random seed] --> SP[Spatter physics<br/>ballistic + drag,<br/>ray-cast landing]
    SP --> GT[(Ground truth)]
    SP --> MJ[MuJoCo Go2<br/>gait, LiDAR, IMU, RGB-D]
  end
  subgraph REAL[Real Go2, real_robot/]
    L1[L1 LiDAR, odometry,<br/>camera] --> RS[RealGo2Session<br/>same API as the simulator]
  end
  MJ --> NAV
  RS --> NAV[Navigation<br/>occupancy grid, frontiers,<br/>planner, safety layer]
  NAV --> ZM[Stage R: zone map<br/>classifier votes per place]
  NAV --> DET[Stage C: stain detector<br/>720p frames]
  DET --> EM[Evidence map<br/>clusters, keep-out]
  EM --> NAV
  EM --> CU[Close-up tour]
  CU --> AN[Measurement +<br/>scene report]
  GT -.scoring only.-> SCORE[Scores vs ground truth]
  ZM -.-> SCORE
  EM -.-> SCORE
  AN -.-> SCORE
```

| Part | Folder | What it does |
|---|---|---|
| Simulator | `sim_env/` | syswonder's MuJoCo Go2 simulator, run in-process: walking gait, MID-360 LiDAR, IMU, RGB-D camera, houses 185 and 186. Plus our spatter generator, scenarios, event playback, run recorder and COCO export |
| Navigation | `navigation/` | 5 cm LiDAR occupancy grid with a low-obstacle layer; frontier exploration; minimum-cost planner; pure pursuit; safety layer; escape moves; inspection and close-up tours; keep-out layer ([`navigation/README.md`](navigation/README.md)) |
| Mapping | `mapping/` | Zone map (camera votes per place, from all headings); mapper (frontiers, look-arounds, viewpoint coverage); relocalisation by scan matching; evidence map |
| Perception | `perception/` | Zone classifier (Test 2's ResNet18 checkpoints); stain detector (red regions, features, random forest); trained models in `perception/models/` |
| Analysis | `analysis/` | BPA measurement (ellipse, angle, direction), area of origin, mechanism classifier; close-up measurement; scene report |
| Real robot | `real_robot/` | `RealGo2Session`: the real dog behind the simulator's session interface. `SimLink` runs the exact real-robot code path against the simulator |
| Scripts | `scripts/` | One script per task (sections 3, 6, 7, 8) |
| Training / evaluation | `training/`, `evaluation/` | Detector and classifier training; BPA evaluation |

**One stack, two robots.** Navigation, mapping and the search talk to a *session* object. That is either
the simulator (`sim_env.runtime.SimSession`) or the real dog (`real_robot.session.RealGo2Session`). So
everything in sections 6 and 7 runs on the real dog unchanged, and `--link sim` tests that exact code
path in simulation.

---

## 3. Setup and reproduction

**Laptop:** native Linux (Ubuntu 22.04 / 24.04), Python 3.10+, driven from a terminal. A GPU helps
rendering but isn't required; the stain detector and classifiers run on the CPU. Phase 2 uses at most
`PHASE2_THREADS` threads (default 2), so it can run next to other robot software (a TurtleBot / ROS 2
terminal).

```bash
git clone https://github.com/CDJ7/Unitree-Dog-Claude-Dog-.git ~/Unitree-Dog-Claude-Dog-
cd ~/Unitree-Dog-Claude-Dog-/Phase_2_Investigator
python3 -m venv ~/go2venv && source ~/go2venv/bin/activate     # or reuse Test 1's venv
./scripts/setup.sh --check     # read-only: GPU, Python, rendering
./scripts/setup.sh             # simulator submodule (~520 MB, shallow) + Python packages
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # zone classifier
python -m pytest -q            # 99 tests, about 2 minutes
```

For the real dog you also need Test 1's CycloneDDS and Unitree SDK setup, and the lab zone classifier
file: see [`real_robot/README.md`](real_robot/README.md) section 1.

<details><summary>Windows + WSL2 instead of native Linux</summary>

Clone under `~`, not `/mnt/c`. `nvidia-smi` must work inside WSL: that comes from the **Windows** NVIDIA
driver; never install a Linux NVIDIA driver inside WSL. The MuJoCo viewer and our windows (GLFW, no Qt)
open through WSLg; if no window appears, run `wsl --update` then `wsl --shutdown` in PowerShell.
</details>

**Reproducing every result.** Outputs go to `outputs/` (gitignored); the files quoted in this README are
copies in `docs/media/` and `evaluation/results/`.

| Result | Command | Time | Result file |
|---|---|---|---|
| Stage A checks (walking + every sensor) | `python scripts/check_sim.py --env scenesmith_house_185 --json docs/media/a1_check.json` | minutes | `docs/media/a1_check.json` |
| BPA on ideal measurements (section 5) | `python evaluation/run_bpa_eval.py` | 5–10 min | `evaluation/results/bpa_eval.json` |
| Mechanism classifier, ideal (section 5) | `python training/train_mechanism_classifier.py` | 2 min | `evaluation/results/mechanism_classifier.json` |
| Stage R mapping (section 6.3) | `python scripts/map_zones.py --random 1854 --video` | minutes (323 s of robot time) | `docs/media/stage_r/sim_r1854_map_report.json` |
| Go to zone | `python scripts/goto_zone.py --map outputs/zone_map/r1854 --zone victim_area bed_area lounge_area desk_entry_area` | minutes | `docs/media/stage_r/sim_goto_4zones.json` |
| Relocalisation, real-robot code path | `python scripts/goto_zone.py --map outputs/zone_map/r1854 --backend real --link sim --odom-offset 1.5 -2 40 --zone bed_area` | minutes | `docs/media/stage_r/sim_goto_relocalised.json` |
| Stain detector (section 7.1) | `python training/train_stain_detector.py` | ~25 min | `docs/media/stage_c/detector_metrics.json` |
| Close-up mechanism classifier (section 7.4) | `python training/train_mechanism_simclose.py` | ~1 h | `docs/media/stage_c/mechanism_simclose.json` |
| Full mission (sections 7.2–7.5) | `python scripts/investigate.py --scenario 1 [--no-keepout] [--camera-height 1.0] [--video]` | ~12 min (S1: 694 s wall time) | `docs/media/stage_c/s*_report*.json` |
| Re-analyse with another classifier | `python scripts/reanalyse.py outputs/investigate/* --model ideal` | 1 min | `docs/media/stage_c/missions_ideal.json` |
| The report as PDF | `bash report/build_pdf.sh` | 1 min | `Phase2_Report.pdf` |

---

## 4. Stage A: the simulated crime scene

Source: [`docs/stage_a_checklist.md`](docs/stage_a_checklist.md), the tests, and `docs/media/a*`.

### 4.1 Simulator

- **The simulator:** syswonder's MuJoCo Go2 simulator, using its own native Python classes (Go2 gait,
  sensors, houses), run in-process and unmodified as a git submodule. Docker, ROS 2 and Robonix are not
  needed ([plan section 2](docs/plan.md#2-simulator-route)). Our own environment, `csi_simple_room`, is
  added through a symlink overlay with a merged manifest (`sim_env/environments.py`).
- **Sensors:** a MID-360 LiDAR model (1536 rays, −7° to 52°, 10 Hz, plus a 720-ray planar scan), IMU,
  odometry (ground truth in simulation), and a 320×240 front RGB-D camera at 5 Hz. Close-ups are rendered
  at 1920×1080.
- **Gait limits:** 0.4 m/s forward, 0.15 m/s sideways, 0.5 rad/s.

```mermaid
flowchart LR
  SC[Scenario YAML<br/>or random seed] --> B[scenario_scene.py]
  B --> P[Props: mannequins,<br/>obstacles, distractors]
  B --> G[Spatter generator<br/>ballistic + drag]
  G -->|every flight step ray-cast<br/>against the visible scene| L[Landing on walls,<br/>floor, furniture]
  L --> S[Stains as flat ellipsoids<br/>W/L = sin alpha + tails]
  L --> GT[Ground truth JSON]
  P --> SIM
  S --> SIM[MuJoCo + syswonder Go2<br/>gait, LiDAR, IMU, RGB-D]
  SIM --> NAV[Navigation: map, frontiers,<br/>camera patrol, safety, inspect]
  NAV -->|cmd_vel| SIM
  GT --> PB[Event playback]
  SIM --> REC[Run recorder]
  SIM --> DS[COCO dataset]
```

### 4.2 Spatter in the simulator

The generator is in `sim_env/spatter/`.
- **Launch:** droplets leave an origin according to a mechanism: impact, cast-off, projected, drip, or
  transfer (a smear).
- **Flight:** each droplet flies under gravity and quadratic drag. Every flight step is ray-cast against
  the visible scene (`MjSurfaces`), so stains land where the camera sees surfaces: walls, floor,
  furniture.
- **Stains as geometry:** MuJoCo 3.3.7 drops texture alpha, so each stain is a flat ellipsoid with the
  ground-truth width, length (W/L = sin α) and direction, plus a tail and satellites. Smears are streaking
  chains.
- **Ground truth** (`sim_env/build/scenarios/<id>/ground_truth.json`):
  - every event: origin, mechanism, weapon category, swing path;
  - each droplet's launch, impact point, impact angle and direction;
  - every stain and smear; the mannequins, obstacles and distractors;
  - the stain clusters, which are the inspection targets.
- **Tests:** landing within 1 mm and 0.5° of an analytic reference; rendered stains satisfy W/L = sin α
  within 0.03 between 20° and 70°, with orientation within 4°; all five mechanisms generate and render.

### 4.3 Scenarios

| # | Scenario | Where | Events | Weapon category | Stains | Clusters |
|---|---|---|---|---|---|---|
| 1 | `s1_living_room_blunt` | house 185 living room | impact on the west wall, cast-off back-swing onto the floor | blunt (pipe) | 504 | 7 |
| 2 | `s2_living_room_projected` | house 185 desk corner + bathroom | projected (arterial-style) on the east wall, drip trail through the door | edged (knife) | 155 | 4 |
| 3 | `s3_bedroom_fall` | house 186 bedroom (north-east) | low impact (head on nightstand), drip, hand smear on the wall | none (fall) | 158 | 6 |
| 4 | `s4_bedroom_castoff` | house 186 bedroom (desk) | stab: small impact on the south wall, two overhead cast-off swings onto the bed | edged (knife) | 313 | 19 |
| 5 | `s5_simple_room_bat` | `csi_simple_room` (our package) | impact on the south wall, drag smear on the floor, drip trail from the bat | blunt (bat) | 470 | 7 |
| 6 | `s6_apartment_vinyl` | `csi_apartment` (10 x 7 m, 5 rooms) | 8 red vinyl / tape pieces on floors and walls, 5 red objects | - | - | 8 |
| 7 | `s7_office_vinyl` | `csi_office` (14 x 8 m, corridor + 6 rooms) | 8 red vinyl / tape pieces, 5 red office objects | - | - | 8 |
| 8 | `s8_warehouse_vinyl` | `csi_warehouse` (12 x 9 m, rack aisles, lab, office) | 7 red vinyl / tape pieces, 4 red pieces of equipment | - | - | 7 |

Scenarios 6-8 match the crime-dog mission's real tests: the points of interest are red vinyl / tape pieces
(9 x 9 cm and 30 x 5 cm), not spatter, and there are no mannequins
([Multi-room buildings](#multi-room-buildings-scenarios-6-8)).

Scenarios 1-5 also have mannequins (capsule figures; the victim in its final posture), obstacles in the
robot's path, and **3 red distractors** (a towel, mug, cushion or book) that are not blood.
`--random SEED` makes seeded random scenarios in any of the three environments. The configurations are in
`sim_env/scenarios/configs/`; `sim_env/scenarios/analytic/` holds four older analytic scenarios used by
the simulator-free BPA tools (section 5).

![Scenario 1 overview](docs/media/a3_s1_living_room_blunt.jpg)

*Figure 4.1: scenario 1, the scene, the spatter and its ground truth. Sheets for all five:
`docs/media/a3_*.jpg`.*

### 4.4 Running the simulator

```bash
./scripts/run_sim.sh --scenario 1                               # teleop in the MuJoCo viewer
./scripts/run_sim.sh --scenario 1 --mode sensors                # live sensor viewer (drive with the keys)
./scripts/run_sim.sh --scenario 1 --mode explore --viewer       # autonomous exploration, watched live
./scripts/run_sim.sh --scenario 1 --mode inspect                # explore + camera patrol + inspect stains
./scripts/run_sim.sh --scenario 1 --mode playback --viewer      # event reenactment (MP4 without --viewer)
./scripts/run_sim.sh --scenario 2 --mode record                 # record camera/depth/LiDAR/poses
./scripts/run_sim.sh --mode dataset                             # COCO dataset of stain regions
./scripts/run_sim.sh --scenario 3 --mode render                 # overview sheet of a scenario
./scripts/run_sim.sh --random 7 --mode explore                  # a seeded random scenario
./scripts/run_sim.sh --mode check                               # walking + every sensor
```

The first launch of a scenario builds it (spatter landing on the scene, about 10 s) and caches it in
`sim_env/build/`.

**Teleop keys** (click the window first). Speeds latch: each press adds one step (0.1 m/s, 0.25 rad/s,
0.05 m/s strafe) up to the gait's limits.

| Key | Action | Key | Action |
|---|---|---|---|
| W / S | forward / back | Q / E | strafe left / right |
| A / D | turn left / right | Space | stop |
| R | reset | Esc | quit |

The **sensor viewer** shows the front RGB and depth, a third-person view, the 2-D LiDAR scan, the 3-D
cloud from above (with the odometry path) and from the side, and the IMU, odometry and command readouts.

![Sensor viewer](docs/media/a1_sensors_house185.gif)

*Figure 4.2: the sensor viewer in house 185.*

### 4.5 Exploration and inspection with ground-truth targets

The robot explores each scenario on its own (frontiers), then runs a camera-coverage patrol so the
camera actually looks at every reachable surface. For each stain cluster it then stands off at 2–3
angles with line of sight and takes the 320×240 frame plus a 1920×1080 close-up with depth, intrinsics
and pose. (Stage C replaces the ground-truth targets with the dog's own detections.)

| Scenario | Path | Camera coverage (surfaces / floor) | Collisions | Inspection |
|---|---|---|---|---|
| S1 | 53 m | 73 % / 81 % | 0 | 5/5 targets |
| S2 | 14 m | 60 % / 78 % | 0 | 2/2 |
| S3 | 9 m | 64 % / 79 % | 0 | 2/2 (stains partly hidden by the victim) |
| S4 | 13 m | 54 % / 70 % | 0 | 2/4 (the south wall has no reachable view) |
| S5 | 45 m | 59 % / 54 % | 0 | 6/6 |

*Source: [`docs/stage_a_checklist.md`](docs/stage_a_checklist.md).*

![Scenario 1 exploration map](docs/media/a4_s1_living_room_blunt_map.jpg)

*Figure 4.3: scenario 1 after exploration and inspection: the map, the path and the inspection views.*

### 4.6 Event playback, recorder and interfaces

- **Event playback** (`sim_env/playback.py`): the attacker's arm and weapon follow the swing; droplets
  fly their exact trajectories, and each stain appears when its droplet lands; smears grow behind a hand;
  the victim walks or collapses. The input is a list of `EventDescription`s: from ground truth now, and
  from the analysis later (`--from-descriptions` shows that path).
- **Data export:** a run recorder and a COCO stain dataset builder (`training/build_coco_dataset.py`).
  The formats are in [`docs/recording_format.md`](docs/recording_format.md).

![COCO samples](docs/media/a6_coco_samples.jpg)

*Figure 4.4: samples of the simulator's COCO stain dataset, with automatic labels from MuJoCo's
segmentation.*

`sim_env/interfaces.py` defines the types that live sessions, the real dog and recorded runs all produce:

| Type | Contents |
|---|---|
| `CameraFrame` | rgb, depth in metres, K, T_world_cam (OpenCV convention), `backproject`, `project` |
| `LidarScan` | planar scan + 3-D cloud, T_world_lidar |
| `RobotState` | pose, velocity, IMU, last cmd_vel |
| `EventDescription` | input to event playback |

Driving goes through `navigation/velocity.py` (cmd_vel, speed limits, dead-man). Recorded runs are read
back with `sim_env.recorder.RunReader`.

---

## 5. Bloodstain analysis on ideal measurements

Source: `evaluation/results/bpa_eval.json` and `evaluation/results/mechanism_classifier.json`. These
measure the analysis itself on ideal segmentations of the simulated stains: no robot, no camera.

### 5.1 Method

**BPA analysis** (`analysis/bpa/`):
1. Fit an ellipse to each stain's body, excluding the tail, to get the impact angle (W/L = sin α) and
   the travel direction.
2. Undo the camera perspective using depth and the camera pose.
3. Find the area of convergence on the surface.
4. Find the area of origin with straight lines, the tangent method, or gravity-corrected ballistic
   back-tracing.
5. Report a 95 % uncertainty ellipsoid.

**Mechanism classifier** (`analysis/classifier/`):
- gradient boosting on 24 interpretable features of a stain group;
- mechanisms map to weapon categories through `sim_env/config/weapon_mapping.yaml`, which also records
  how reliable each inference is;
- explanations always say "consistent with", never certainty.

```bash
python scripts/generate_scenario.py --scenario 1   # spatter + ground truth, no simulator needed
python evaluation/run_bpa_eval.py                  # the evaluation below
python training/train_mechanism_classifier.py      # the ideal-data classifier
```

### 5.2 Results

| Measure | Result |
|---|---|
| Impact angle error, median / 90th percentile (2,341 stains, 34 scenarios) | **1.9°** / 6.5° |
| Travel direction error, median; reversed | 0.6°; 1.7 % |
| Area of origin, straight-line method, median error (33 events) | 0.70 m |
| Area of origin, gravity-corrected, median error (90th percentile) | **0.12 m** (0.95 m) |
| True origin inside the 95 % ellipsoid | 88 % |
| Mechanism classifier, test accuracy (250 groups, split by scenario) | **0.94** |

<p float="left">
  <img src="evaluation/results/angle_error.png" width="49%" alt="impact angle error"/>
  <img src="evaluation/results/origin_error.png" width="49%" alt="area of origin error"/>
</p>

*Figure 5.1: impact-angle error (left) and area-of-origin error by method (right).*

### 5.3 Discussion

- **The straight-line method over-estimates the height.** That is the textbook bias of string methods.
  Tracing the drops back along ballistic curves corrects most of it (0.70 m → 0.12 m median).
- **The camera path degrades with distance.** With a 1920×1080, 40° close-up camera, the median angle
  error is 1.1–2.0° up to 1 m from a stain, and 12° at 1.5 m (`bpa_eval.json`, `camera_standoff`). This
  shapes the close-up design of section 7.4: the dog stands about 0.5 m from floor stains.
- **These are upper bounds.** Section 7 measures the same analysis on the dog's own close-ups, where
  it is lower.

![Camera standoff](evaluation/results/camera_standoff.png)

*Figure 5.2: impact-angle error against camera distance.*

---

## 6. Stage R: the dog maps the room and tags its zones

### 6.1 Why a self-built map

In Test 2 the real dog decided "where am I" and "which way" from camera views. Its classifier reached
0.814 on a held-out lab session. But the camera shows the zone the dog **faces**, not where it **stands**:
open-area accuracy was 0.24 facing one way and 0.90 facing another (Test 2 report, section 7.6). Test 2's
zone map fixed this with five operator-labelled recording sessions.

Phase 2 makes the map **without any labels**:

| | Test 2 zone map | Phase 2 Stage R |
|---|---|---|
| Who makes the map | You: drive and press zone keys in 5 recording sessions | **The dog: it explores on its own** |
| What the map knows | Where the dog walked, and the zone labels you keyed in | **The room's walls and furniture (LiDAR occupancy map)**, and camera zone votes at every place, from every direction |
| Where it can go | Only along walked corridors | Anywhere the LiDAR saw free, with real obstacle clearance |
| Localisation | From the classifier (needs a walk through 2–3 zones; 0.6 m) | **From the LiDAR geometry** (one look-around) |
| New room or moved furniture | Record and label again | Run `map_zones.py` again |

### 6.2 Method

- **Zone map** (`mapping/zone_map.py`):
  - classifier votes per 0.25 m cell, in 8 heading bins averaged over the bins, so staring one way can't
    outvote a look-around;
  - 3×3 smoothing, then a flood fill of the free space that never crosses walls;
  - per zone: area, confidence, and a goal point deep inside the zone and away from obstacles.
- **Mapper** (`mapping/mapper.py`):
  1. frontier exploration, with a full-circle look-around at each goal;
  2. the LiDAR sees a whole room from a few spots, so frontiers run out early. A coverage phase then
     visits viewpoints about 1 m apart until every reachable area has had a look-around.
- **Relocalisation** (`mapping/localize.py`): the real dog's odometry restarts at every boot. After one
  look-around, its LiDAR points are matched to the saved map by FFT correlative scan matching (2° steps,
  then 0.5°). A low score stops the run instead of driving on a wrong map.
- **Go to zone** (`scripts/goto_zone.py`): relocalise; plan to the zone's goal point and drive with the
  safety layer (the map keeps updating from the live LiDAR); look around on arrival as a second opinion.

```bash
python scripts/map_zones.py --random 1854 --video               # simulation, scored against the true zones
python scripts/goto_zone.py --map outputs/zone_map/r1854 --list
python scripts/goto_zone.py --map outputs/zone_map/r1854 --zone victim_area bed_area
```

### 6.3 Results in simulation

**The test scene:** house-185 scene r1854, which Test 2's classifier never saw in training. Files are in
`docs/media/stage_r/`.

| Mapping run (`sim_r1854_map_report.json`) | Value |
|---|---|
| Robot time / path | 323 s, 35.7 m |
| Look-arounds / camera frames tagged | 13 / 617 |
| Collisions | 0 |
| Zone goal points in the right zone | **4/4** zones on the map |
| Map cells in the right zone | 0.667 overall |
| ... by zone | victim_area 0.954, desk_entry_area 0.813, bed_area 0.615, lounge_area 0.603, bathroom 0.000 |

| # | File | Event | Weapon category |
|---|---|---|---|
| 1 | `s1_living_room_blunt.yaml` | impact spatter + cast-off from back-swing | blunt |
| 2 | `s2_kitchen_edged.yaml` | projected (arterial-style) + drip trail | edged |
| 3 | `s3_hallway_fall.yaml` | low impact against furniture, drip, hand smear | none (fall) |
| 4 | `s4_bedroom_castoff_edged.yaml` | two overhead cast-off swings + drip | edged |

`python -m sim_env.scenarios.random_scenario --seed N` makes more. Each
scenario includes red distractor objects that are not blood, to test false
positives.

## Crime-dog mapping: points of interest and the crime path

The dog maps an unknown room, avoids objects and floor stains, puts blood-like stains and objects on a map
of points of interest, and reconstructs the likely crime path (attack spot -> final location) without a body
or bloodstain-pattern analysis. Stain segmentation (U-Net), YOLO-World and a TD7 local-driving policy run on
the GPU. The same code runs on the real Go2 over Wi-Fi (`scripts/real_mission.py`; real-dog results below).
Held-out sim test (20 full missions): attack spot within 1 m in 50%, best final location within 1 m in 60%.
Details, commands, results and limitations: [docs/crime_mapping.md](docs/crime_mapping.md).

```bash
python scripts/crime_mission.py --scenario 5        # outputs/mission/s5_simple_room_bat/map.png
```

**Update (3 Dec 2026):** the points of interest on the real tests are red vinyl / tape pieces. The mission is
now one decision loop (explore a frontier, look from a camera viewpoint, check a likely piece up close, or stop)
with a policy distilled in a whole-mission simulator: on 200 held-out missions it takes **2.2 min** against
3.7 min for explore -> patrol -> revisit and confirms the same share of pieces (58.5 % vs 59.5 %), with fewer
false confirmations (0.46 vs 0.53 per mission). Method and table: [navigation/README.md](navigation/README.md#mission-policy-one-decision-loop-mission_policypy-rl);
results file: `docs/media/mission_policy/`.

### Real dog, run 15: the first fully successful run

On 5 Dec 2026 (`docs/media/real_runs/20261205/run15_*`), with the dog started in the middle of its section of
the lab after a power cycle:

```bash
python scripts/real_mission.py --ip 192.168.0.10 --photo-tour 420    # Wi-Fi; someone stands by with the remote
```

* **12 x 12 m box** around the start (`--extent`).
* **The distilled policy alone:** it mixes close checks of promising pieces into exploring (as in the first real
  runs, which were the most accurate). Making it explore everything first (`--explore-first`) confirmed pieces
  from passing glances: 2 of run 9's 4 confirmed pieces were not vinyl.
* **The close photo decides:** after the search, a photo tour photographs every confirmed piece from a planned
  spot; found in its photo -> confirmed, not found -> rejected.
* **Review window** (`analysis/review_gui.py`): every photo, yes / no labels, the map, and "Go to it"; then the
  dog walks back to its start.

| | Run 15 |
|---|---|
| Search | 268.5 s; 37 candidates from 492 sightings: 7 confirmed, 1 unconfirmed, 29 rejected |
| Photo tour | 74.5 s; all 7 confirmed pieces found in their photos, 1.15-1.42 m away, 0.10-0.34 m from where the map put them |
| User's labels | **all 7 confirmed pieces are red vinyl** (walls C0, C1, C5, C6; floor C2, C3, C4); the unconfirmed C10 is not |
| False confirmations | **0** |
| Stuck | 3 times, all in one corner; the dog backed out each time |
| Whole run | 11.1 min; back within 0.26 m of the start |

![Run 15: every confirmed piece in its close photo](docs/media/real_runs/20261205/run15_photo_tour_sheet.jpg)

![Run 15: map](docs/media/real_runs/20261205/run15_map.png)

The earlier real runs and what each one changed: [docs/crime_mapping.md](docs/crime_mapping.md#first-real-dog-runs-with-the-single-decision-loop-2026-12-05).

### Multi-room buildings (scenarios 6-8)

Three generated buildings (`sim_env/buildings.py`), each several rooms joined by 1 m doorways, with red vinyl /
tape pieces (9 x 9 cm, 30 x 5 cm) on floors and walls in the rooms, as on the real tests, plus red objects that
are not vinyl (a bath mat, toy box, extinguisher, toolbox, bucket, mugs, books):

![The three buildings](docs/media/buildings_overview.jpg)

```bash
python scripts/building_missions.py --jobs 3           # all three, 3 at a time (~20 min): outputs/buildings/
python scripts/building_missions.py --scenario 7       # one building
python scripts/building_missions.py --scenario 7 --video 7   # + mission.mp4 of the run (~3 min on 2 threads)
./scripts/run_sim.sh --scenario 6 --mode sensors       # drive around one yourself
```

Each run is the **real dog's code path** against the simulator (as `scripts/check_real_adapter.py`): the 10 cm
guard, the dog's footprint and speeds, the red-vinyl detector, the object tracks and the single decision loop
with the distilled mission policy (`weights/mission_policy.pt`), then the photo-only verification. Outputs per
building in `outputs/buildings/<scenario>/`:

- `lidar_map.ply`: a **3-D LiDAR map** of the building (every LiDAR point, 5 cm voxels, coloured by height; opens
  in CloudCompare / MeshLab / Open3D), and `lidar_map_3d.png` with the points of interest and the true pieces;
- `map.png`, `report.html`, `pois.json`: the mission's 2-D map, report and verified points of interest;
- `mission.mp4` (with `--video`): the mission as a video, then the result maps (below);
- `result.json`: per piece, per room, false confirmations, map coverage, timing; `outputs/buildings/summary.md`
  across the buildings.

Results (2026-12-03, after the wall-piece fixes; one run each, 10 min limit; `docs/media/buildings/summary.json`,
per building `*_result.json`):

| Building | Vinyl confirmed | Wall pieces | False confirmed | Floor mapped | Mission | Collisions |
|---|---|---|---|---|---|---|
| Apartment (10 x 7 m, 5 rooms) | **8/8** | 3/3 | 0 | 98 % | 8.0 min | 0 |
| Office floor (14 x 8 m, corridor + 6 rooms) | 5/8 | 0/2 | 0 | 83 % | 4.5 min | 0 |
| Warehouse (12 x 9 m, rack aisles, lab, office) | 6/7 | 2/2 | 0 | 98 % | 10.0 min (limit) | 0 |

**Wall pieces: 5 of 7 confirmed** (before the fixes: 0 of 7), placed within 4-6 cm. **Floor pieces: 14 of 16
confirmed**, within 0-2 cm. The two missed wall pieces and one missed floor piece are in office rooms the dog did
not go into (the meeting room behind its table, office 2; the store room is too cluttered to turn in): the policy
stopped with frontiers left once the camera had seen 70 % of the mapped floor. The other missed floor piece (the
warehouse site office) was seen twice from far away and not checked before the 10 min limit. The earlier run, before the
fixes: 14/16 floor + 1 probable, 0/7 wall, 3.7-5.6 min (`docs/media/buildings/before_wall_fix/`).

Why the wall pieces were missed, and the fixes (`docs/crime_mapping.md`, *Wall pieces*): the camera's depth for a
wall came only from LiDAR points, and low on a wall near the dog there are none, so a piece 25-30 cm up got no
position or was projected onto the floor behind the wall. Walls now take their depth from the occupancy map. That
brought in false detections through doorways and past furniture edges, so the map is not trusted beside a
depth jump, a blob in front of a much farther background counts as cut off, and an object that is unlike the vinyl
over all its photos is never confirmed. Check spots must see the piece (line of sight on the map).

| Apartment | Office | Warehouse |
|---|---|---|
| ![](docs/media/buildings_s6_lidar3d.png) | ![](docs/media/buildings_s7_lidar3d.png) | ![](docs/media/buildings_s8_lidar3d.png) |
| ![](docs/media/buildings_s6_map.png) | ![](docs/media/buildings_s7_map.png) | ![](docs/media/buildings_s8_map.png) |

#### The office mission on video

The whole office mission (4.5 min of simulated time; the 2-D map and the 3-D LiDAR map are held for 4 s each at the
end): **[`docs/media/buildings_s7_office_mission.mp4`](docs/media/buildings_s7_office_mission.mp4)** (1152 x 600,
59 s, 5 MB). Below it is sped up (2 s of sim per frame):

![The office mission, sped up](docs/media/buildings_s7_office_mission.gif)

*Left: the dog from above (the buildings have no ceiling; north up). Right, top: the dog's front camera. Right,
bottom: its live map: grey = not yet mapped, white = free, light green = floor the camera has seen, black =
walls; the dog (black dot and heading), its path, its current goal (purple x), the red objects it is tracking
(orange = seen, green = the tracker confirmed it as vinyl-like) and the true vinyl positions (blue rings, for
the viewer only; the dog does not know them). The header shows the sim time, the path length, the tracker's
count and the decision it is carrying out. The tracker's count is before the photo-only verification, which
decides the final result.*

![Four moments of the office mission](docs/media/buildings_s7_office_mission_stills.jpg)

*At 22 s it turns to look at an unseen surface; at 99 s it goes to check a likely piece in a side office; at 180 s and
262 s it explores the corridor's last frontiers before stopping.*

The run with the video is the same run as the table above: rendering does not change the run (same 25 decisions,
74.2 m, 5/8 confirmed, 0 false, 4.49 min; `docs/media/buildings/video_run_s7_office_vinyl_result.json`). Making the
GIF and stills from a video: `python scripts/media/video_to_readme.py <mission.mp4> <out.gif> <out_stills.jpg>`.

Sim-specific settings (`sim_env/config/vinyl_sim.yaml`): the simulator camera's own model (75.2 deg, 4:3; the
real dog's is 86.5 deg, 16:9) and its own vinyl calibration (how this camera measures a 9 cm piece); the real dog
keeps `real/real_go2.yaml`'s. The policy, tracker, guard and
navigation are the real dog's.


## Results so far

See `evaluation/results/` (graphs + JSON) and the table in
[docs/plan.md](docs/plan.md#7-bpa-analysis-done-and-first-results).

## Known limitations

Simulation:
- Simulated vs real Go2 (details in [navigation/README.md](navigation/README.md)):
  - The sim LiDAR is a MID-360 model; the real Go2 has an L1. The MID-360's lowest ray is 7 deg down, so low objects (a lying mannequin) are only seen from more than ~2 m away; they stay in the map.
  - Odometry is ground truth.
  - The sim front camera is 320x240 at 5 Hz. Close-ups are rendered at 1920x1080 from the camera position with an emulated body pitch, because the sim gait cannot pitch.
- The simulator's gait clamps to 0.4 m/s forward, 0.15 m/s sideways and 0.5 rad/s, and turns slowly in tight spaces.
- The houses have no ceilings, so cast-off lands on walls, floor and furniture, never overhead.
- The houses' furniture colliders are conservative boxes. Parts of house 186 (behind the bed) are unreachable for the robot, so its scenarios are placed in the reachable part.
- MuJoCo 3.3.7's batched ray cast (`mj_multiRay`) misses some box geoms:
  - Depth: up to ~9% of floor pixels near doorways. `SimSession.camera()` re-casts those pixels, so depth is complete.
  - 3D LiDAR cloud: ~0.5% of rays. Left as is; the 2D scan is unaffected.
- Rendering speed:
  - On CPU only (this cloud container), rendering takes ~100-300 ms per image; the GPU should take a few ms.
  - Physics runs at ~3x real time either way.
- Droplets pass through mannequins; stains are never drawn on people (non-graphic by design).

Analysis:
- Everything is synthetic. The analysis has so far been tested only with perfect segmentation; real images, SAM and RF-DETR errors come later.
- The stain spread model is a heuristic. Angles and directions follow exact geometry, but stain sizes do not come from a fluid model.
- For stains on a single surface, the origin height depends on the assumed impact speeds (stated in the output). The uncertainty ellipsoid includes this effect.
- The weapon-category weights are teaching priors, not casework statistics.

## Folder layout

| Folder | Contents |
|---|---|
| `sim_env/` | Runtime (`SimSession`), interfaces, scenarios (`configs/`, `analytic/`, `random_sim.py`), spatter physics, scene building, playback, recorder, our environment packages (`scene_packages/`: the simple room and the 3 buildings from `buildings.py`) |
| `navigation/` | Velocity interface, teleop, occupancy grid, planner, frontiers, camera coverage, safety layer, explorer (`Navigator`), inspect, close-up tour; `mission_policy.py` (the crime-dog decision loop) and `rl/` (mission environment, distillation) |
| `mapping/` | Zone map, mapper, relocalisation, scoring, evidence map; `config/house185_zones.yaml` (true zone polygons for scoring) |
| `perception/` | Zone classifier wrapper, stain detector, `models/*.pkl` (committed) |
| `analysis/` | BPA maths (`bpa/`), mechanism classifier (`classifier/`), close-up measurement, scene report; crime-dog POI map, crime path, stain verification, object tracks (`tracks.py`), 3-D LiDAR map (`lidar_map.py`) |
| `real/` | The crime-dog mission on the real Go2 over Wi-Fi (`go2_session.py`, `real_go2.yaml`, shared mission steps) |
| `real_robot/` | `RealGo2Session`, `Go2Link`, `SimLink`; the real-dog README and the data-collection plan |
| `scripts/` | `run_sim.sh` and Stage A tools; `real_check`, `record_frames`, `record_zones`, `import_room_map`, `map_zones`, `goto_zone` (Stage R); `investigate`, `reanalyse` (Stage C) |
| `training/` | COCO dataset builder, stain detector and mechanism classifier training, new-room zone retraining (`train_room_zones.py`) |
| `evaluation/` | BPA scoring against ground truth; `results/` (committed figures and JSON) |
| `tests/` | The pytest suite (99 tests) |
| `docs/` | Plans, status, Stage A checklist, recording format; `media/` holds the result files and figures quoted here |
| `report/` | `build_pdf.sh`: `REPORT.md` → `Phase2_Report.pdf` |
| `third_party/robot-unitree-go2-mujoco` | The simulator, as a git submodule |

**Not in git** (`.gitignore`): `outputs/` (all run outputs), `datasets/`, `runs/`, `sim_env/build/`
(cached scenes), `logs/` (real-robot terminal logs), videos and arrays (`*.mp4`, `*.npy`, `*.npz`, except
the copies in `docs/media/`), and model weights (`*.pt`, `*.pth`, `*.pkl`), **except**
`perception/models/*.pkl`, which are small and slow to retrain. The lab zone classifier
(`../Test2/results/real_q1/resnet18/best.pt`, 45 MB) must be copied to the laptop by hand.

---

## 12. References

1. E. Todorov, T. Erez, Y. Tassa, "MuJoCo: A physics engine for model-based control", IROS 2012.
2. syswonder, *robot-unitree-go2-mujoco* (simulator, Go2 model, houses). <https://github.com/syswonder/robot-unitree-go2-mujoco>
3. Unitree Robotics, *unitree_sdk2_python*. <https://github.com/unitreerobotics/unitree_sdk2_python>
4. T. Bevel, R. M. Gardner, *Bloodstain Pattern Analysis with an Introduction to Crime Scene Reconstruction*, 3rd ed., CRC Press, 2008.
5. L. Breiman, "Random Forests", Machine Learning 45, 2001.
6. J. H. Friedman, "Greedy function approximation: a gradient boosting machine", Annals of Statistics 29(5), 2001.
7. F. Pedregosa et al., "Scikit-learn: Machine Learning in Python", JMLR 12, 2011.
8. K. He, X. Zhang, S. Ren, J. Sun, "Deep Residual Learning for Image Recognition", CVPR 2016.
9. S. Thrun, W. Burgard, D. Fox, *Probabilistic Robotics*, MIT Press, 2005.
10. Roboflow, *RF-DETR*. <https://github.com/roboflow/rf-detr>
