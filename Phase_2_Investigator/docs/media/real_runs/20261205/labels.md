# Real Go2 runs, 2026-12-05: labels from the user

The result files here were written by `scripts/real_mission.py`: `run*_verification.json`, `run*_map.png`,
`run*_reconstruction.json` and `run*_mission.log`. The photo sheets were cut from each run's `evidence/`,
`sightings/` and `frames/`.

The labels below are **not** script output. They come from the user, who placed the pieces and reviewed the photos.

**Pieces placed:** 12 red vinyl pieces, **7 on walls** (cabinet sides) and **5 on the floor**. More pieces are on
the far side of the main wall, which neither run reached.

## Run 1: `outputs/real_mission/20261205_173043`

Settings: `--extent 8 8`, 7 min limit. The dog stopped by itself at 125 s.

- **C1** (confirmed, floor, at 2.85, -4.43): **not a vinyl piece**, user: "no c1 was not my piece". It is a red-orange
  part on a rail lying on the floor.
- C0 (confirmed, floor), C2 (probable, wall) and C3 (probable, floor) are vinyl pieces. This comes from the photos;
  the user did not contradict it.
- **C14** (rejected, floor): two floor pieces side by side, merged into one detection and scored similarity 0. Fixed
  in commit 8360ef0.
- 2 pieces were outside the 8 x 8 m box (user: "since the range of the room was too small it didnt see two pieces
  entirely").

## Run 2: `outputs/real_mission/20261205_175532`

Settings: `--extent 12 10 --mission 600`. The dog started in the middle of the room, facing the long side. It
stopped by itself at 104 s.

- C0-C5 (all confirmed) and C6 (unconfirmed) are vinyl pieces. User: "s137 s140 and s142 are not the blood
  splatters, but everthing else is so good job".
- s137, s140 and s142 are three photos in C0's track. They show the orange terminal blocks in an electrical cabinet,
  not vinyl. C0's other photos show a wall piece.
- No false confirmations.
