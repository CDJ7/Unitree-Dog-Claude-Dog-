# Phase 2 Investigator: notes for Claude Code (terminal, Linux laptop)

**Start with [`docs/STATUS.md`](docs/STATUS.md):** where everything stands, the working agreement with the user,
what comes next, and the lessons and gotchas learned the hard way. The results and method are in `REPORT.md`.

The crime-scene search dog for a Unitree Go2:
- **Stage A, simulation:** MuJoCo, spatter physics, scenarios, navigation, inspect, playback.
- **Stage R, the real dog:** it maps the lab and tags zones itself (`mapping/`, `real_robot/`). Done in
  simulation; the first real-dog session follows `LAB_PLAN.md`.
- **Stage C, the crime-scene search:** stain detector, evidence map, keep-out, close-ups and stain analysis
  (`scripts/investigate.py`). Done in simulation only.

Plans: `docs/plan.md` (Stage A/B), `docs/real_robot_plan.md` (Stage R and crime scene C1-C6).
Lab sessions with the real dog follow `LAB_PLAN.md` (Part 1: mapping + go-to-zone, no stain prints; Part 2 later).
Data days follow `real_robot/LAB.md` (step by step; calibration sheets in `real_robot/print/`).
All real-dog data follows `real_robot/DATA_COLLECTION.md` (D1-D5, split by session, Roboflow labels); sheets in
`real_robot/lab_data/*.csv` (committed: ground truth). `scripts/record_frames.py` records frames + pose and never
moves the dog (no SportClient), so it is safe to run with `--link sim`.

## Where things are
- `navigation/`: occupancy grid, frontiers, planner, safety layer, `Navigator` (explorer.py).
  - It talks to a *session*: `sim_env.runtime.SimSession` (simulator) or `real_robot.session.RealGo2Session`
    (real dog, or `SimLink` = the simulator presented like the dog).
- `mapping/`: `zone_map.py` (zone votes per place, flood fill, regions), `mapper.py` (explore + look-arounds +
  viewpoint coverage), `localize.py` (scan matching on a saved map), `evaluate.py` (sim scoring).
- `perception/zone_classifier.py`: loads Test 2's ResNet18 checkpoints.
  - simulation: `../Test2/results/q1/resnet18/best.pt` (in git);
  - lab: `../Test2/results/real_q1/resnet18/best.pt` (not in git).
- `perception/stain_detector.py` + `perception/models/stain_rf_{depth,image}.pkl` (committed): the stain detector.
- `perception/ground_projection.py`: real-dog C3 without camera depth: pixel -> floor point (K, distortion, camera
  height, pitch, pose) or the nearest LiDAR return along the pixels; `locate()` picks floor vs LiDAR. Camera model
  from `outputs/camera_calib/camera.json` (`scripts/calibrate_camera.py`, Session 0 checkerboard + tape rows), else
  RealGo2Session's assumptions. `scripts/validate_ground_projection.py` (sim check) and `investigate.py --image-only`.
- `mapping/evidence_map.py`: detections -> evidence clusters, keep-out disks, GT scoring, stains walked over.
- `navigation/closeups.py`: the close-up tour. `analysis/closeup.py`: per-stain measurement.
  `analysis/scene_report.py`: groups -> mechanism (`perception/models/mechanism_gb_simclose.pkl`) -> origin -> report.
- `scripts/`:
  - `real_check.py`, `map_zones.py`, `goto_zone.py` (Stage R);
  - `investigate.py`, `reanalyse.py` (Stage C);
  - plus the Stage A scripts (`run_sim.sh`, ...).
- `training/`: `train_stain_detector.py`, `train_mechanism_simclose.py`, Phase 2's COCO and mechanism training.
- `report/build_pdf.sh`: `REPORT.md` -> `Phase2_Report.pdf`.
- Outputs go to `outputs/` (gitignored). Logs of robot runs go in `logs/` (gitignored): `cmd 2>&1 | tee logs/<name>.log`.

## Rules
- **Git:** work on `claude/eng6010-test2-crime-scene-0rst3r`. When the user asks, open a PR into `main`.
  **They merge; never merge yourself.** After a merge, restart the branch from `origin/main`.
- **Test 2 (`../Test2/`) is submitted and frozen: never edit it.** Read or import from it only.
- **Do not edit Test 1 (`../go2_stream/`)** unless the user says so; Phase 2 imports its modules.
- **Never run anything that moves the real dog.** That means `map_zones.py --backend real` or
  `goto_zone.py --backend real` without `--link sim`, Test 1's `main.py` / teleop, or any SportClient
  call. Write the command for the user instead.
- These are safe to run yourself:
  - `scripts/real_check.py` (sensors only, no SportClient);
  - anything with `--link sim` or `--backend sim`;
  - `python -m pytest`;
  - `ping 192.168.123.161`, `ip -br addr`, `nmcli con show`;
  - `python ../go2_stream/preflight.py`.
- Every number reported must come from a file a script wrote (`outputs/**/report.json`,
  `outputs/goto/*.json`, `docs/media/**`). Never invent results, and never quote an overwritten run.
  Copy result files that docs quote into `docs/media/` (`outputs/` is gitignored).
- After code changes: `python -m pytest -q` (about 2 minutes; the zone-map, localize and real-session
  tests take seconds).

## Shared laptop
The laptop also runs a TurtleBot / ROS 2 terminal (senior design). Keep Phase 2 light: `PHASE2_THREADS` (default 2)
caps numpy / OpenCV / PyTorch threads. Never kill or change other processes. Don't change `ROS_DOMAIN_ID` or the
TurtleBot's setup; just suggest a separate ROS 2 domain (e.g. 30) if both robots' DDS traffic mixes.

## Real-dog facts (from Test 1 / Test 2 lab sessions)
- **Ethernet:** the laptop is 192.168.123.222/24 and the dog is 192.168.123.161. The interface is
  auto-detected (`real_robot.session.pick_iface`). Direct cable: `../go2_stream/setup_network.sh nmcli <iface>`.
- **APEx lab router (current, Dec 2026):** the user's other project (github.com/CDJ7/APEx-2.0) has a Netgear
  R6700v3, LAN 192.168.0.0/24, no internet; TurtleBot 192.168.0.3 (Wi-Fi), station laptop 192.168.0.2. The dog
  is cabled into a router LAN port; `real_robot/setup_router_network.sh` gives the laptop's adapter
  192.168.123.222/24 (primary, for CycloneDDS, which binds by interface name) + 192.168.0.2/24, no gateway.
  `real_check.py` reports the DDS address from `/tmp/cdds.LOG`. Both robots use DDS domain 0.
- **New room (Dec 2026):** the old lab classifier knows lab_1/lab_2/open_area/shelves only. Retraining:
  area names in `real_robot/room_zones.yaml`; `scripts/record_zones.py` (sensors only, terminal keys 1..N,
  Test 2's run layout in `datasets/room_zones/`); `training/train_room_zones.py` runs Test 2's
  `q1_supervised/train.py` unchanged (by_order split: last run test, second-to-last val), writes
  `outputs/room_zones/<model>/test_metrics.json` and installs `perception/models/room_zones.pt` (not in git),
  which `default_real_model()` prefers in `map_zones.py` / `real_check.py`. Walkthrough: `real_robot/LAB.md`.
- **Room 101 (the new room):** a ready map from APEx-2.0 (`real_robot/room101/`, room frame, 5 cm) with the user's 4
  zones digitised (`zones.yaml`: zone_1 yellow, zone_2 blue, zone_3 red, zone_4 cyan) and a start spot (1 m in
  front of the TurtleBot dock, facing away). `scripts/import_room_map.py` -> `outputs/zone_map/room101` (ZoneMap
  with fixed polygon zones, `ZoneMap.set_polygons`). `goto_zone.py` / `record_zones.py --map` relocalise with
  the start hint (`localize.align(hint=)`; refuses if the whole-map fit is clearly better elsewhere: the room
  is nearly symmetric). Go-to-zone there needs no classifier; `record_zones.py --map` labels frames from the pose.
- **LiDAR:** use `rt/utlidar/cloud_deskewed`, which is in the odometry frame and has the body removed.
  `rt/utlidar/cloud` is in the upside-down sensor frame: the floor looks like an obstacle there.
- The floor is about 0.31 m below the body origin (`--body-height`; `real_check.py` measures it).
- At small rates the Go2 barely turns on the spot. Navigation turns at 0.5 rad/s.
- **Stopping:** any key in the terminal (`TerminalKeys`), the Unitree remote, or a Test 1 teleop key ends
  an autonomous run. The map so far is saved.
