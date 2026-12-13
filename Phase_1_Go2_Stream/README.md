# Phase 1 (Test 1): the Go2 streams, drives, sees and maps

**14-20 Oct 2026.** The first stage of the ENG 6010 Go2 project: get the laptop talking to the real Unitree Go2 EDU
(camera, LiDAR, state), drive it safely from the keyboard, detect objects with YOLO and measure how far away they are,
build the same pipeline in a MuJoCo simulation, and rehearse a first autonomous "approach and act" mission.

This folder keeps everything about Phase 1 in one place for reference. **The Phase 1 code stays in
[`../go2_stream/`](../go2_stream/README.md)**: Test 2 and Phase 2 load it from that path (`go2_stream/teleop.py`,
`camera.py`, `lidar.py`, `proximity_guard.py`, `config.yaml`), and Test 2 is frozen, so it cannot move.

| In this folder | What it is |
|---|---|
| [`phase1_summary.md`](phase1_summary.md) | The Phase 1 write-up (15 Oct): architecture, what works, the accuracy results in simulation, known limitations, next phases |
| [`phase1_results/`](phase1_results/) | The committed simulation results: object map, per-object error, top-down map, `accuracy.csv` |
| [`Phase1_Summary_and_Phase2_Plan.pptx`](Phase1_Summary_and_Phase2_Plan.pptx) | The Phase 1 slides (20 Oct): what was built, the mission in simulation, the Phase 2 plan; also as PNGs in [`slides/`](slides/) |

**The whole project:** Phase 1 (here) → [Test 2](../Test2/README.md) (simulated crime scene, zone classifier, RL search)
→ [Phase 2](../Phase_2_Investigator/README.md) (the crime-scene investigator on the real dog; final report
[`FINAL_REPORT.md`](../Phase_2_Investigator/FINAL_REPORT.md)).

---

## What Phase 1 built

| | What | Where in `go2_stream/` | Tested |
|---|---|---|---|
| **Link** | Ethernet + DDS to the Go2 EDU (`unitree_sdk2py`, CycloneDDS 0.10); a static IP for the laptop | `setup_network.sh`, `config.yaml` | On the real dog |
| **Camera** | Front camera (VideoClient JPEG, or multicast H.264) into a latest-frame buffer | `camera.py` | On the real dog |
| **LiDAR + state** | `rt/utlidar/cloud`, `rt/sportmodestate`, `rt/lowstate`; point-cloud parser and 3-D viewer | `lidar.py` | Streaming on the real dog |
| **Teleop** | Keyboard driving: 20 Hz control thread, speed limits, a 0.3 s dead-man, a watchdog, StopMove on every exit; an autonomy hook later stages drive through | `teleop.py`, `main.py` | On the real dog |
| **Detection with distance** | YOLO boxes, distance and 3-D position from the LiDAR points projected into the image | `perception/`, `run_detection.py` | Still images; the slides report about 12 % distance error at 1-3 m on the real robot |
| **Simulation** | A MuJoCo room with a kinematic Go2, rendered camera and depth through the *same* detection code; `SimSportClient` with the SportClient's methods | `sim/`, `run_sim.py`, `config/sim.yaml` | Headless tests |
| **Object map** | Sightings merged into an object map, scored against the simulator's true positions | `mapping/`, `run_mapping_eval.py` | In simulation (below) |
| **Preflight** | A pre-run check of the link, state, LiDAR and camera | `preflight.py` | With fakes; later used before every lab session |
| **Mission** | Approach and act: on the operator's go-ahead, walk to a detected object, stop 1.05 m away, sit, stand up; finishes by dead reckoning when the object leaves the view | `behavior/` | 20 tests with a fake robot, end to end in the MuJoCo sim |

![The Phase 1 architecture: robot and simulator feed the same pipeline](slides/slide-1.png)

*The Phase 1 slides (20 Oct), slide 1: what was built on the real robot, in simulation, and on top of both.*

## Results

**Object mapping in simulation** (`phase1_summary.md`, Run A: scripted survey, ground-truth labels; raw files in
[`phase1_results/`](phase1_results/)): 8 of 9 objects found, median 3-D position error **0.08 m**, mean 0.21 m, worst
0.98 m (the dining table, whose top the 0.3 m-high camera looks under), 0 false positives. With YOLO instead of
ground-truth labels (Run C): 7 of 9 found, median 0.052 m; YOLO missed the untextured box and backpack.

| Top-down object map | Error per object |
|---|---|
| ![](phase1_results/map_topdown.png) | ![](phase1_results/error_per_object.png) |

**From the Phase 1 slides (20 Oct):** about 12 % distance error at 1-3 m on the real robot, a 20 Hz control loop with a
0.3 s dead-man stop, 70 automated tests passing, and the approach-and-sit mission working in simulation.

![The mission rehearsed in simulation](slides/slide-2.png)

*Slide 2: the approach-and-sit mission in simulation: go-ahead, approach, finish blind, stop 1.05 m away, sit, stand.*

## Timeline (git history of `go2_stream/`)

| Date | Commit | What |
|---|---|---|
| 14 Oct | `be8d488` | Camera + LiDAR streaming and keyboard teleop |
| 14 Oct | `7c80229` | YOLO detection with LiDAR distance and 3-D position |
| 15 Oct | `e4ac433` … `47407e4` | MuJoCo room and kinematic Go2; sim camera and depth through the real pipeline; preflight; object map and accuracy report |
| 15 Oct | `9e3150a`, `dfa7388` | README and the Phase 1 summary; OpenGL-render results |
| 16 Oct | `875614f` … `dc53069` | Approach-and-act mission: go-ahead feedback, detection flicker, dead reckoning, pose-drift dry run |
| 20 Oct | `a527b69` | Phase 1 summary and Phase 2 plan slides |
| 1-2 Dec | `953cf68`, `c9ca9b6`, `149328e` | Added during Phase 2: Wi-Fi teleop (`main_wifi.py`) and the **10 cm LiDAR proximity guard** (`proximity_guard.py`) that the real-dog missions use |

All the Phase 1 branches (`phase1-sim`, `claude/unitree-go2-streaming-control-g0sxqj`, `feature/approach-and-act`,
`feature/blind-approach`, `fix/mission-go-feedback`, `go2-wifi-teleop-guard`) are fully merged into `main`.

## What the later stages reused

| Later stage | Uses from Phase 1 |
|---|---|
| **Test 2** | The teleop and its autonomy hook (speed caps, dead-man, StopMove) for every real-dog run; camera and state readers; `config.yaml` |
| **Phase 2, Stage R** | `real_robot/session.py` drives the dog through `teleop.py` and reads `camera.py` / `lidar.py` over Ethernet; `setup_network.sh` and `preflight.py` before each session |
| **Phase 2, crime-dog mission** | The 10 cm LiDAR proximity guard (`proximity_guard.py`) checks every motion command on the real dog; `main_wifi.py`'s Wi-Fi LiDAR |
| **The safety rules** | Dead-man, speed caps, StopMove on every exit, manual input wins, the remote in hand: unchanged from Phase 1 to the final run |

![Slide 3: the Phase 2 plan](slides/slide-3.png)

*Slide 3: the plan for Phase 2 written at the end of Phase 1: real-robot test, search and calibrate, a custom detector,
record each find, toward mapping evidence such as blood spatter.*

## Run it

The full instructions are in [`../go2_stream/README.md`](../go2_stream/README.md) (network, CycloneDDS + SDK install,
staged bring-up, controls, detection, simulation, mapping, preflight, the mission, Wi-Fi).

```bash
cd ~/Unitree-Dog-Claude-Dog-/go2_stream
./setup_network.sh detect                  # find the Ethernet interface; then: ./setup_network.sh nmcli <iface>
python preflight.py                        # sensors only
python main.py                             # camera + LiDAR + keyboard teleop (the dog moves: remote in hand)
python run_sim.py                          # the MuJoCo room, no robot needed
python run_mapping_eval.py --gt            # the object-map accuracy run in simulation
python -m pytest -q tests                  # the Phase 1 tests
```
