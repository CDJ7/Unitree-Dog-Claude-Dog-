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
