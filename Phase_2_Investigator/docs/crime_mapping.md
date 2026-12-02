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
python scripts/real_mission.py --ip 192.168.0.10 --dry-run              # senses only, never moves
python scripts/real_mission.py --ip 192.168.0.10 --extent 6 5 --explore 240 --patrol 180
```

## Limitations

* **Floor-only scenes are the weak spot** (35% of attack spots within 1 m even with perfect detection): the
  direction of a drip trail is not in the drop positions.
* **Everything learned is simulation-trained.** The stain U-Net has only seen simulated stains and rooms; on the
  real dog compare it with the colour rules (`POIDetectorConfig(stain_model=None)`) before trusting it. YOLO-World
  is a general model, but the sim's props are simple boxes, so its object scores here say little.
* **Real dog: untested.** The camera's field of view and mount (`real/real_go2.yaml`) are estimates; floor-stain
  positions depend on the camera height and pitch. Calibrate before trusting positions. The real session was run
  against the simulator (`check_real_adapter.py`: attack 0.79 m, 0 collisions on scene 5).
* **Low obstacles** (~0.2 m boxes) are seen late by the simulated LiDAR (lowest ray 7 deg down), so the dog
  sometimes brushes one with a leg: 33 contact episodes in 5 of 20 tuning missions with pure pursuit, 3 in 2 of
  19 with the TD7 driver.
* **Model weights are not in git** (`*.pt` is gitignored): `weights/stain_unet.pt` and `weights/td7_driver.pt`
  are on the lab laptop; the commands above rebuild them (about 2.5 h in total).
* The scenes come from one random generator: the rules were checked on held-out scenes, but all scenes share its
  assumptions (for example, a drip-trail victim sits against a wall).
