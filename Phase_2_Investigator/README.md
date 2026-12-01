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
Everything in sections 4–7 runs **in simulation**. The real-dog software is written and tested against the
simulator, but has **not yet run on the dog** (section 8).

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

Every scenario also has mannequins (capsule figures; the victim in its final posture), obstacles in the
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

The bathroom was never entered, so it has no camera votes: its doorway is narrower than the 0.32 m
planning radius, and the map labels it from the neighbouring zone.

| Go to zone on that map | Result |
|---|---|
| All four mapped zones, simulator frame (`sim_goto_4zones.json`) | **4/4 arrived**, 17.7–27.5 s each, 0 collisions. The camera look-around agreed every time. |
| Real-robot code path through the simulator, odometry offset by (1.5 m, −2 m, 40°) (`sim_goto_relocalised.json`) | Relocalised from one look-around at (4.88, 1.76), heading −2°, against the true start (4.88, 1.78, 0°); score 0.99. Then **2/2 arrived**. At victim_area the camera said lounge_area (0.44): the facing-versus-standing confusion, which the map overrides. |

<p float="left">
  <img src="docs/media/stage_r/sim_goto_4zones.png" width="49%" alt="go to zone, four zones"/>
  <img src="docs/media/stage_r/sim_goto_relocalised.png" width="49%" alt="go to zone after relocalisation"/>
</p>

*Figure 6.1: go-to-zone on the dog's own map: the four zones in the simulator frame (left), and two zones
through the real-robot code path after relocalisation (right).*

### 6.4 Discussion: two lessons that changed the method

- **Coverage, not frontiers, fills the zone map.** With frontiers alone, exploration ended after a few
  goals, and most cells were labelled only by the flood fill. So the coverage phase was added.
- **Narrow gaps get the dog wedged.** Letting the coverage phase use the 0.24 m "tight" planning radius
  sent the dog into a gap where it wedged: 4 failed goals in a row, and cell accuracy 0.553
  (`sim_r1854_tight_radius_report.json`). Coverage keeps the normal radius.
- **The map beats a single view.** At victim_area the camera voted for the wrong zone; the map, built
  from votes over many headings and places, put the dog in the right one.

---

## 7. Stage C: the crime-scene search

One command runs the whole mission, using only the dog's own detections (ground truth is used only for
scoring):

```bash
python scripts/investigate.py --scenario 1 --video
```
1. explore and look around (as in Stage R);
2. detect stains on the 720p camera every second, and put them on the map;
3. keep off floor evidence;
4. take close-ups of every confirmed cluster;
5. measure every stain and write a scene report.

### 7.1 Stain detector (C2)

`perception/stain_detector.py`, CPU only, with no GPU or deep network.
- **Why colour alone isn't enough:** the scenes contain red distractors (a towel, mug, cushion, book) in
  the same red as blood. What separates them is the pattern (many small spots, or one flat mark) and the
  geometry (lying flat on a surface, rather than standing out from it).
- **Why 720p:** at the navigation camera's 320×240, most droplets are under a pixel. A colour check there
  found 23 % of stain pixels, against 99 % of distractor pixels. So the detector works on frames like the
  Go2's 1280×720, 100° stream.
- **Pipeline:** red mask → regions (spatter grouped) → features → random forest.
  - shape and colour: spot count, fill, size, saturation spread;
  - geometry from depth: physical size, height, surface normal, flatness, the depth step to the
    surrounding surface. The **image-only** model leaves these out; it is the one for the real dog, whose
    camera has no depth.
- **Data:** labels from the simulator's segmentation; split by scene: 18 random scenes train, 4 validate,
  and the 5 hand-made scenarios test.

| Test, 5 hand-made scenarios (`docs/media/stage_c/detector_metrics.json`) | With depth | Image only (real-dog case) |
|---|---|---|
| Region precision / recall | 0.919 / 0.973 | 0.920 / 0.923 |
| Red distractors called a stain (207 regions) | 4.8 % | 5.8 % |
| Visible stain clusters found per view | 0.783 | 0.754 |

![Detector examples](docs/media/stage_c/detector_examples.jpg)

*Figure 7.1: test-scene views. Regions judged stain are red, with their probability; rejected ones are
grey. The red book on the side table is rejected.*

### 7.2 Evidence map (C3)

`mapping/evidence_map.py`:
- Each detection becomes a 3-D point with a surface normal.
- It joins the nearest cluster within 0.35 m on a similar surface.
- Each cluster has a surface (floor / wall / raised), a zone, and its views and probabilities.
- A cluster is **confirmed** after 2 frames with a mean probability ≥ 0.5, so one-off false alarms drop
  out.

### 7.3 Keep-out (C4)

- **Planning:** confirmed floor evidence becomes a keep-out layer in the costmap. It adds a high cost
  (+60) wherever the body would touch it, so paths go around evidence. A doorway covered by a drip trail
  stays passable, because it is a cost and not a wall.
- **Viewpoints:** never placed on evidence.
- **Metric:** floor stains walked over (the body rectangle over a stain), and how many of those were
  walked over **after** the dog had found them.

| Scenario 1, the same mission (`s1_report_keepout.json`, `s1_report_no_keepout.json`) | **With keep-out** | Without |
|---|---|---|
| Ground-truth clusters found | 5/7 | 5/7 |
| Red distractors flagged as evidence | 0/3 | 0/3 |
| Floor stains walked over | **24/84** | 56/84 |
| ... of those, after the dog had found them | **20** | 52 |
| Collisions | 0 | 0 |

<p float="left">
  <img src="docs/media/stage_c/s1_evidence_map.png" width="49%" alt="evidence map with keep-out"/>
  <img src="docs/media/stage_c/s1_evidence_map_no_keepout.png" width="49%" alt="evidence map without keep-out"/>
</p>

*Figure 7.2: scenario 1 as the dog mapped it, with keep-out (left) and without (right): zones in colour,
path in blue, confirmed evidence as red dots (f = floor, w = wall), keep-out in pink, ground-truth clusters
as grey circles. Video: [`s1_investigation.mp4`](docs/media/stage_c/s1_investigation.mp4).*

- **Missed clusters:** both are on furniture. One is 9 stains near the west wall at 1.2 m; the other is
  3 stains at 2.7 m, above the camera's view.
- **Keep-out cuts the floor stains walked over by more than half, but not to zero.** It is a cost, not a
  wall, so a trail through the only doorway can still be crossed, and it only protects stains already
  found.

### 7.4 Close-ups and stain analysis (C5)

After the search, `investigate.py` continues on its own:
1. **Close-up tour** (`navigation/closeups.py`): aim points across every confirmed cluster. The dog
   stands about 0.5 m from floor stains, and 0.5–1.3 m from walls when furniture or a body is in the way.
   It takes 1920×1080, 40° close-ups. (In simulation this is an emulated evidence camera; the real Go2
   camera is coarser, see section 8.)
2. **Measurement** (`analysis/closeup.py`): every red blob goes through the section-5 measurement
   (surface plane from depth, perspective undone, ellipse, angle, direction). Duplicates across frames
   are merged.
3. **Scene report** (`analysis/scene_report.py`): stain groups (0.3 m), the mechanism classifier, the
   weapon categories the pattern is "consistent with" (never an identification), a gravity-corrected area
   of origin for impact and projected groups, and a per-zone `scene_report.md`.

**A mechanism classifier for close-ups** (`training/train_mechanism_simclose.py`):
- **The problem:** on the dog's own close-ups, the section-5 classifier called scenario 1's impact
  "projected". A controlled test traced it to **coverage**: even ideal measurements of only the stains the
  close-ups covered were classified "projected", because close-ups miss the small round stains at a
  pattern's edges.
- **Tried and dropped:** retraining on degraded synthetic measurements was worse.
- **What worked:** training on stain groups measured from **simulated close-ups**, taken the way the
  mission takes them, from 58 random scenes in all three houses (367 groups), together with the ideal
  synthetic groups. The model was chosen on validation; the 5 hand-made scenarios (30 groups) were never
  used in training.

| Classifier (`docs/media/stage_c/mechanism_simclose.json`) | Validation (89 groups) | **Test (30 groups)** |
|---|---|---|
| Phase 2 original (ideal synthetic) | 0.809 | 0.700 |
| Simulator close-ups only | 0.888 | 0.867 |
| **Close-ups + ideal synthetic** (`perception/models/mechanism_gb_simclose.pkl`) | 0.933 | **0.967** |

![Inspection close-ups](docs/media/stage_c/s1_closeups.jpg)

*Figure 7.3: close-ups of four detected clusters in scenario 1. The west-wall impact spatter is clearly
resolved; floor stains on wood are much harder.*

### 7.5 The full mission on all five scenarios

Search with keep-out, close-ups, and analysis with the close-up classifier. Files:
`docs/media/stage_c/s*_report*.json` and `missions_simclose.json`.

| Scenario | Clusters found | Stains in found clusters | Distractors flagged | Floor stains walked over (after found) | Collisions | Close-ups | Stains measured | Angle error (median) | Mechanism | Origin error |
|---|---|---|---|---|---|---|---|---|---|---|
| S1 living room, blunt | 5/7 | 0.98 | 0/3 | 24/84 (20) | 0 | 8 | 191 | 6.2° | **2/2** | 0.42 m |
| S2 living room, projected | 3/4 | 0.98 | 0/3 | 0/34 | 0 | 1 | 120 | 6.1° | **1/1** | 0.62 m |
| S3 bedroom, fall | 4/6 | 0.94 | 0/3 | 16/140 (0) | 0 | 3 | 43 | 6.6° | **1/1** | 0.68 m |
| S4 bedroom, cast-off | 1/19 | 0.57 | 0/3 | 0/17 | 0 | 0 | – | – | – | – |
| S5 simple room, bat | 4/6 | 0.98 | 0/3 | 1/44 (1) | 0 | 3 | 190 | 5.9° | **1/1** | 0.40 m |
| S4 with an emulated 1.0 m mast camera | 4/19 | 0.65 | 0/3 | 0/17 | 0 | 1 | 19 | 4.9° | 0/1 | 2.0 m |

- **The same measurements with the original classifier** get 2/4 mechanisms right in S1–S3
  (`missions_ideal.json`); the close-up classifier gets 4/4.
- **S1's scene report** (`docs/media/stage_c/s1_scene_report.md`) reads: "impact spatter … consistent
  with a blunt swung object (e.g. bat, pipe, hammer)", with an area of origin about 1.2 m above the floor.
  The truth: a pipe, origin at 1.55 m.
- **S4 is a hardware limit:** 15 of its 19 clusters are cast-off on top of the bed (about 0.6 m), above
  the dog's camera (0.41 m), so no distance or angle can see them. The one cluster found (the wall impact)
  had no reachable standing spot for close-ups. An emulated 1 m mast raises cluster recall from 1/19 to
  4/19, but its one analysed group is wrong (impact; truth cast-off): the bed top would also need
  close-ups from above.

### 7.6 Failures found and fixed on the way

| Problem | Cause | Fix |
|---|---|---|
| Wedged in the S1 bathroom doorway for the rest of a run | LiDAR points inside the 3 cm safety margin made every escape move count as a hit | Straight and sideways moves count only the points they bring closer; turns keep the strict rule (the legs stick out past the body box, and the relaxed rule let a leg scrape a wall) |
| Wedged in an S5 corner at 84 s | The escape planner chose moves the safety filter then zeroed, or slowed to 8 mm/s | Keep the best move unless the filter would leave it unable to move the robot; try such moves when backing off has no room (`Navigator.escape`) |
| A side-step during look-arounds | It ignored keep-out: S1 walked over 47 instead of 24 floor stains | Reverted |
| Training stuck for over an hour | A mask seen almost edge-on projected pixels out to near infinity, so the ellipse fit looped over billions of slices | Implausible extents (over 3 m, or 20,000 slices) are rejected; real smears still pass |
| Trained models missing from git | Phase 2's `.gitignore` excluded every `*.pkl` | `perception/models/*.pkl` are committed |

**What the two training fixes have in common:** the stain detector at 320×240 and the mechanism
classifier on ideal data both failed until they were trained on data taken *the way the robot takes it*.
The fix was the training data, not a bigger model. The real-dog data plan (section 8) follows the same
rule.

---

## 8. The real dog: what is ready, and the data plan

**Built and tested against the simulator through `SimLink`** (the dog has not run them yet):

| Command | What it does | Dog moves? |
|---|---|---|
| `python scripts/real_check.py` | Sensor check: pose, LiDAR, floor height, camera, classifier, map snapshot | **No** |
| `python scripts/record_frames.py --set train` | Full-resolution camera frames + pose + LiDAR map while **you** drive with the remote (data collection) | **No** (no SportClient) |
| `python scripts/import_room_map.py` | Room 101: the APEx LiDAR map + drawn zones become a zone map; `goto_zone.py --map outputs/zone_map/room101` then relocalises from a start spot and drives to the zones, with no mapping run and no classifier | No |
| `python scripts/record_zones.py` + `python training/train_room_zones.py` | Teach the zone classifier a new room: label areas with terminal keys while you drive, then retrain with Test 2's recipe; the model is installed for mapping | **No** |
| `python scripts/map_zones.py --backend real` | Explore the lab autonomously, look around at each stop, build the zone map | **Yes** |
| `python scripts/goto_zone.py --map <dir> --backend real --zone lab_2` | Relocalise on the map, then walk to the zone | **Yes** |

Add `--link sim` to any of them to rehearse against the simulator presented as the dog.

**How the real dog is connected** (`real_robot/session.py`):
- **LiDAR:** the L1's deskewed cloud (`rt/utlidar/cloud_deskewed`, in the odometry frame with the body
  removed) becomes a planar scan plus obstacle points. The raw `rt/utlidar/cloud` is in the upside-down
  sensor frame, where the floor looks like an obstacle (a Test 2 lab lesson). Directions with no return
  are "no information", not "free", so a sparse cloud can't carve free space through walls.
- **Pose:** odometry; relocalisation (section 6.2) handles the restart at every boot.
- **Motion:** through Test 1's teleop autonomy hook: speed caps (0.3 m/s), a 0.3 s dead-man, StopMove on
  every exit, and manual input wins. The safety layer stops at 0.40 m from the nose and slows from
  0.90 m (larger than in simulation).
- **Stopping:** any key in the terminal, the Unitree remote, or a Test 1 teleop key. The map built so far
  is saved.

**Working with the real dog:**
- **Lab days:** [`LAB_PLAN.md`](LAB_PLAN.md). Part 1 (mapping and go-to-zone) needs no stain prints.
  There is a clear red line before anything gets printed.
- **All real data:** [`real_robot/DATA_COLLECTION.md`](real_robot/DATA_COLLECTION.md). It covers:
  - five datasets (D1–D5): the lab map; camera calibration; detector photos; search runs on a held-out
    day; close-ups for analysis;
  - a session programme, split by day;
  - tape-measured ground truth;
  - Roboflow labelling, with a COCO export for RF-DETR-Seg on the laptop GPU.

---

## 9. Limitations and future work

**Simulation:**
- **LiDAR:** the simulated LiDAR is a MID-360 model; the real Go2 has an L1. The MID-360's lowest ray is
  7° down, so low objects (a lying mannequin) are only seen from more than about 2 m away; they stay in
  the map.
- **Odometry:** ground truth in simulation. Real odometry drifts; long runs will need continuous
  scan-matching correction (plan step R7).
- **Gait:** clamps to 0.4 m/s forward, 0.15 m/s sideways and 0.5 rad/s, turns slowly in tight spaces, and
  cannot pitch the body, so close-ups use an emulated pitch.
- **Scenes:** the houses have no ceilings (cast-off lands on walls, floor and furniture, never overhead).
  Furniture colliders are conservative boxes; parts of house 186 (behind the bed) are unreachable, so its
  scenarios are placed in the reachable part.
- **MuJoCo ray casts:** 3.3.7's batched ray cast misses some box geoms: up to about 9 % of floor depth
  pixels near doorways (re-cast, so depth is complete) and about 0.5 % of 3-D LiDAR rays (left as is).
- **Rendering:** about 100–300 ms per image on CPU only, a few ms on a GPU. Physics runs at about 3×
  real time.
- **Stains:** droplets pass through mannequins, so stains are never drawn on people (non-graphic by
  design). Stains are geometry with ideal colour; real stains vary in colour, dry, and soak into fabric.

**Analysis:**
- **The stain spread model is a heuristic.** Angles and directions follow exact geometry, but stain
  sizes don't come from a fluid model.
- **Origin height on one surface** depends on the assumed impact speeds (stated in the output); the
  uncertainty ellipsoid includes this.
- **Weapon-category weights** are teaching priors, not casework statistics.

**On the real dog (next):**
1. **Stage R runs:** `real_check.py`, `map_zones.py --backend real`, `goto_zone.py`; tune the floor
   height, scan band and speeds; measure zone-map accuracy and arrivals (LAB_PLAN Part 1).
2. **Stain detection:** fine-tune RF-DETR-Seg on the simulator COCO set plus the Go2's photos of printed
   patterns (data plan D3) on the laptop GPU, and compare it with the random forest's image-only model.
   Region positions come from the floor plane (camera height and pitch, data plan D2) and the LiDAR,
   because the Go2's camera has no depth.
3. **Analysis with the Go2's own camera:** it resolves about 2 mm per pixel at 1 m, against droplets of
   1–5 mm. The data plan (D5) measures what is still possible at true scale, and tests the measurement
   chain on clearly labelled enlarged prints. A higher-resolution camera or a mast would be the next step
   if needed.
4. **Raised surfaces:** a higher camera finds more, but furniture tops need close-ups taken from above.
5. **Reenactment and GUI (C6):** event playback from the analysed event, and a browser page served from
   the laptop.

---

## 10. How Phase 2 builds on Test 1 and Test 2

| From | What Phase 2 reuses | How |
|---|---|---|
| **Test 1** (`../go2_stream/`) | Ethernet/DDS setup, camera and LiDAR readers, teleop with speed caps, dead-man and StopMove, `preflight.py`, `setup_network.sh` | Imported unchanged by `real_robot/session.py` (`Go2Link`) |
| **Test 2** (`../Test2/`) | The ResNet18 zone classifiers: simulation (`results/q1/resnet18/best.pt`) and lab (`results/real_q1/resnet18/best.pt`) | Loaded by `perception/zone_classifier.py` |
| **Test 2** | The lab lessons: the deskewed LiDAR topic, the floor height (~0.31 m), facing-versus-standing camera errors, larger stop distances, holding out whole sessions | Built into Stage R's design and the data plan |

Test 2 is submitted and frozen: Phase 2 reads and imports from it, and never changes it.

---

## 11. Repository layout and what is not in git

| Folder | Contents |
|---|---|
| `sim_env/` | Runtime (`SimSession`), interfaces, scenarios (`configs/`, `analytic/`, `random_sim.py`), spatter physics, scene building, playback, recorder, our environment package (`scene_packages/`) |
| `navigation/` | Velocity interface, teleop, occupancy grid, planner, frontiers, camera coverage, safety layer, explorer (`Navigator`), inspect, close-up tour |
| `mapping/` | Zone map, mapper, relocalisation, scoring, evidence map; `config/house185_zones.yaml` (true zone polygons for scoring) |
| `perception/` | Zone classifier wrapper, stain detector, `models/*.pkl` (committed) |
| `analysis/` | BPA maths (`bpa/`), mechanism classifier (`classifier/`), close-up measurement, scene report |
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
