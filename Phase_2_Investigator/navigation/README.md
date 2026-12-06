# Navigation (Stage A4, used by Stages R and C)

Everything moves the robot through `velocity.py` (`cmd_vel`: body-frame vx, vy, wz), with project
limits 0.3 m/s forward, 0.15 m/s backward, 0.15 m/s sideways, 0.5 rad/s, and a dead-man (commands
expire after 0.5 s unless re-sent).

| Module | What it does |
|---|---|
| `occupancy.py` | 5 cm log-odds grid from the LiDAR. The 2D scan carves free space and marks walls. Points of the 3D cloud between 4 and 70 cm high go into a persistent low-obstacle layer (lying mannequins, boxes, table edges the scan plane passes over). |
| `planner.py` | Minimum-cost path (scikit-image MCP, Dijkstra) on a costmap: obstacles inflated by 0.24 m, plus a soft penalty out to 0.6 m that keeps paths centred. |
| `frontier.py` | Frontier clusters (free cells next to unknown space). The goal is the reachable cell near a frontier with 0.5 m of clearance; attempted goals are never repeated. |
| `coverage.py` | Camera coverage: which wall, furniture and floor cells the front camera has seen (76 deg FOV, line of sight). Then a greedy patrol of viewpoints that see the most unseen surface. |
| `local.py` | Pure pursuit plus the safety layer (details below). |
| `explorer.py` | `Navigator` combines these at 10 Hz: `explore()`, `patrol()`, `go_to()`, `turn_to()`, collision log. |
| `inspect.py` | Inspect point: standoff views at 0 and ±25 deg with line of sight, sensor frame plus 1920x1080 close-up per view. |
| `closeups.py` | Close-up tour (Stage C): aim points across each confirmed evidence cluster, a standing spot about 0.5 m from floor stains (0.5–1.3 m from walls when something is in the way), and the order to visit them. |

`OccupancyGrid` also has a **keep-out** layer (Stage C): `set_keepout(disks)` marks confirmed floor
evidence, and `costmap(..., keepout_cost=60)` adds a high cost wherever the robot's body would touch it.
It is a cost, not a wall, so a doorway covered by a drip trail stays passable. Rays with no LiDAR return
(NaN) carve no free space.


The safety layer works independently of the map:
- **Obstacle points:** the current scan, the last second of low cloud points, and occupied map cells within 1.2 m.
- **Forward and backward motion:** slows from 0.6 m of clearance in the travel direction and stops at 0.2 m.
- **Turning:** refused if the body footprint, moved by the next 0.3 s of motion, would cover any point.
- **Straight and sideways moves** count only the points they bring closer, so a point already inside the margin doesn't freeze a move away from it (the S1 doorway wedge). Turns keep the strict rule, because the legs stick out past the body box.
- **When turning is refused:** a short collision-free manoeuvre (turn, arc, straight or sideways step), chosen to maximise clearance. The best-scoring move is kept unless the safety filter would leave it unable to move the robot (under 0.06 m/s and 0.2 rad/s); then the best one the filter lets through is used.
- **Escape:** when backing off fails to move the robot, `Navigator.escape()` tries such filtered moves (the S5 corner wedge).
- **Real dog:** `real_robot.session.real_safety_config()` stops at 0.40 m and slows from 0.90 m.

A run never needs a human. If it gets stuck (no progress for 8 s), it backs off and gives up on that goal.

## Mission policy: one decision loop (`mission_policy.py`, `rl/`)

The crime-dog mission (real dog: `scripts/real_mission.py`; simulator buildings: `scripts/building_missions.py`)
no longer runs explore -> camera patrol -> revisit as three phases. It runs one loop. At every decision the dog
lists its options and a policy picks one:

| Option | What it is |
|---|---|
| frontier | up to 6 frontier goals (the edge of the mapped area) |
| view | up to 4 camera viewpoints that would show unseen floor / wall |
| check | up to 4 stand-off spots 0.8-1.3 m from a promising stain track, facing it (one check per track) |
| stop | end the mission |

Each option is described by 12 numbers (kind, distance, travel time, expected new map / camera area, the track's
vinyl-likeness and photos, ...) and 8 global ones (time used, map and camera coverage, open / confirmed tracks).

Stain photos are grouped into object-level tracks (`analysis/tracks.py`): a photo's position error grows with
range, so close photos decide where a piece is, and a track seen up close (<= 1.6 m) and vinyl-like from 2
viewpoints is confirmed on the way past, with no trip back.

**The distilled policy** (`weights/mission_policy.pt`, the default; a 20 -> 64 -> 64 -> 1 MLP that scores each
option) was distilled in `rl/mission_env.py`, a 2-D whole-mission environment built on the real map, coverage and
tracker code (3-7 tape pieces on floors and walls, 3-10 red distractors, a detection model fitted to the dog's
runs). The teacher tries every option in a copy of the world (it knows where the tape and distractors are) and
finishes the mission with a base policy. The student sees only what the dog sees and learns the teacher's choice
(cross-entropy to softmax(Q / 2), 3 DAgger iterations, `rl/distill_mission.py`). Ideas from Co-NavGPT2 (a planner
choosing among described frontiers), TARE / Go2_planner_suite (value per travel time over frontiers and
viewpoints) and go2-semantic-nav (object tracks, reachable stand-off goals).

Held-out test, 200 missions the policy never trained on (`docs/media/mission_policy/distill_v1_results.json`;
the tuned weights: `heuristic_cem_log.txt`):

| Policy | Score | Tape confirmed | False confirmed | Mission time |
|---|---|---|---|---|
| Old explore -> patrol -> revisit | 17.3 | 59.5 % | 0.53 | 3.7 min |
| Hand-set weights (`heuristic`) | 17.0 | 54.5 % | 0.47 | 2.8 min |
| Hand-set weights tuned on mission score (`weights/mission_heuristic_tuned.json`) | 20.3 | 68 % | 0.59 | 3.9 min |
| **Distilled (`weights/mission_policy.pt`)** | **20.2** | 58.5 % | **0.46** | **2.2 min** |
| Teacher (knows the truth; 60 missions) | 27.7 | 74 % | 0.35 | 2.6 min |

Score = 10 x tape confirmed - 8 x false confirmed - 15 x unmapped fraction - 2 x minutes. Choose the policy with
`--policy` (`heuristic`, a `.json` of tuned weights, or a `.pt`); `--phased` on the real dog runs the old three
phases.

**On the real dog** (`scripts/real_mission.py`), the distilled policy runs on its own in a 12 x 12 m box, so it
checks promising pieces up close while it explores; afterwards each confirmed piece's photo-tour photo decides
its verdict (`photo_tour.tour_verdicts`). Run 15 (5 Dec 2026): 7 confirmed, all 7 red vinyl by the user's
labels, 0 false, 3 stuck events. Run 22, the final run, recorded on video: 11 confirmed, all 11 vinyl, 0 false,
4 stuck events, 12.3 min ([Phase 2 README, section 8.3](../README.md#83-the-final-run-on-video-run-22)). Wrapping the policy in `ExploreFirstPolicy` (`--explore-first`) was faster to
map but confirmed pieces from passing glances (run 9: 2 of 4 confirmed pieces not vinyl). What did not help: a stronger teacher, softer / sharper targets, bigger networks (the teacher's values
come from 2 rollouts and are noisy; details in `docs/crime_mapping.md`).

**Planner escape when boxed in** (`planner.CostField`, after real run 18): the robot's cell may sit inside an
inflated obstacle zone, so the planner lets it leave through a 0.35 m escape disk. When that still reaches fewer than
200 cells (boxed in, for example by someone's legs), the disk widens to 0.6 m, then 0.9 m, and may cross occupied
cells; the 10 cm LiDAR guard still stops the dog before anything it would touch (`tests/test_planner_escape.py`).

## Where simulation and the real Go2 differ

| | Simulation | Real Go2 |
|---|---|---|
| LiDAR | MID-360 model: 1536 rays, -7 to 52 deg, 10 Hz, plus a 720-ray planar scan | Unitree L1. `real_robot/session.py` turns its deskewed cloud (`rt/utlidar/cloud_deskewed`, odometry frame) into a 360-direction planar scan plus obstacle points |
| Low obstacles | The lowest MID-360 ray is 7 deg down, so 0.2 m-tall things are only seen beyond ~2 m (they stay in the map) | The L1 sees the ground close to the robot; the floor is about 0.31 m below the body (`--body-height`) |
| Pose | Simulator ground truth | Odometry, restarting at every boot; relocalisation by scan matching (`mapping/localize.py`); drift over long runs |
| Gait | Scripted trot, clamps to 0.4 m/s, 0.15 m/s sideways, 0.5 rad/s; cannot pitch the body | Sport mode `Move(vx, vy, wz)` through Test 1's teleop (0.3 m/s cap, 0.3 s dead-man, StopMove on exit) |
| Camera | 320x240 at 5 Hz, 60 deg for navigation; 1280x720 frames for the stain detector; 1920x1080 close-ups with an emulated pitch | The Go2 front camera, no depth. Its real size and field of view are measured in data plan D2 (`real_robot/DATA_COLLECTION.md`) |
| Contacts | Any robot contact except feet on the floor is logged as a collision | Not sensed |

The real dog is connected by `real_robot.session.RealGo2Session`, which presents the same session
interface as the simulator, so `Navigator` runs on it unchanged. See [`../real_robot/README.md`](../real_robot/README.md).
