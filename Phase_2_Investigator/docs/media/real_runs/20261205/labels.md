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

## Run 9: `outputs/real_mission/20261205_203155`

Settings: the new defaults (`scripts/real_mission.py --ip 192.168.0.10 --photo-tour 420`): whole room (30 x 30 m map,
no box), explore first, camera check on the map, photo tour, review window, walk back to the start.

The labels were set by the user in the review window at the end of the run (`run9_labels.json`, written by
`analysis/review_gui.py`; the window shows the photo tour's photos):

| Piece | Verdict | Surface | Tour photo | User's label |
|---|---|---|---|---|
| C0 | confirmed | floor | found | **vinyl** |
| C1 | confirmed | wall | found | **vinyl** |
| C3 | unconfirmed | wall | found | **vinyl** |
| C2 | probable | floor | found | not vinyl |
| C4 | confirmed | wall | not found | not vinyl |
| C5 | confirmed | floor | not found | not vinyl |

The user also sent the dog to C2 twice from the window ("Go to it"); neither new photo found the piece
(`run9_photos/C2_goto1.jpg`, `C2_goto2.jpg`).

## Run 20: `outputs/real_mission/20261205_223254`

New vinyl pieces (put down before run 18). Settings as run 17, plus the planner fix. Labels set by the user in the
review window (`run20_labels.json`):

| Piece | Verdict | Surface | Tour photo | User's label |
|---|---|---|---|---|
| C0 | confirmed | floor | found | **vinyl** |
| C1 | confirmed | wall | found | **vinyl** |
| C3 | confirmed | floor | found | **vinyl** |
| C4 | confirmed | wall | found | **vinyl** |
| C5 | confirmed (unconfirmed before its tour photo) | wall | found | **vinyl** |
| C7 | confirmed (probable before) | floor | found | **vinyl** |
| C9 | confirmed (probable before) | floor | found, 0.65 m off | **vinyl** |
| C10 | confirmed | floor | found | **vinyl** |
| C11 | confirmed | wall | found | **vinyl** |
| C2 | confirmed | floor | skipped (no clear view) | **vinyl** |
| C12 | confirmed | wall | found | not vinyl (orange items in a machine behind glass) |

C8 (confirmed before its tour photo) was not found in its photo and was rejected; the user sent the dog back to it
once (`run20_photos/C8_goto1.jpg`, not found either). Not labelled.

## Run 19: stopped after 3 s

The dog had been carried back to the middle after run 18 (its odometry still read the run 18 spot). No results.

## Run 18: `outputs/real_mission/20261205_221927`

New vinyl pieces. The photo tour was cut short (the dog was boxed in, see crime_mapping.md), so the user labelled
from the search photos in the review window (`run18_labels.json`):

| Piece | Verdict | Surface | User's label |
|---|---|---|---|
| C0, C1, C2 | confirmed | wall | **vinyl** |
| C3, C4, C6, C8 | confirmed | floor | **vinyl** |
| C5 | probable | wall | not vinyl |
| C9 | unconfirmed | floor | **vinyl** (missed) |
| C11 | unconfirmed | wall | **vinyl** (missed) |

C10 (confirmed, hue 4.0) was rejected when its close photo did not show it; not labelled.

## Run 17: `outputs/real_mission/20261205_220636`

Settings: as run 16, plus the orange rule (`verify.max_hue: 4.5`). Labels set by the user in the review window
(`run17_labels.json`):

| Piece | Verdict | Surface | Tour photo | User's label |
|---|---|---|---|---|
| C0 | confirmed | wall | found | **vinyl** |
| C1 | confirmed | wall | found | **vinyl** |
| C2 | confirmed | floor | found | **vinyl** |
| C3 | confirmed | floor | found | **vinyl** |
| C6 | rejected (unconfirmed before its tour photo) | floor | not found | not vinyl |
| C7 | unconfirmed | - | not in the tour | not vinyl |

The user sent the dog to C6 three times and to C2 once from the window (`run17_photos/*_goto*.jpg`). C4 and C5
were rejected as orange and not shown in the window; their crops (`run17_orange_rejected_C4_C5.jpg`) show the
orange rail part and an orange object, not vinyl (judged from the photos; not labelled by the user).

## Run 16: `outputs/real_mission/20261205_215329`

Settings: the same as run 15. Labels set by the user in the review window (`run16_labels.json`):

| Piece | Verdict | Surface | Tour photo | User's label |
|---|---|---|---|---|
| C0 | confirmed | wall | found | **vinyl** |
| C1 | confirmed | floor | found | **vinyl** |
| C2 | confirmed | floor | found | **vinyl** |
| C4 | confirmed | floor | found | **vinyl** |
| C5 | confirmed | wall | found | **vinyl** |
| C3 | confirmed | wall | found | not vinyl (the orange part on the floor rail) |
| C6 | confirmed (unconfirmed before its tour photo) | floor | found | not vinyl (the same rail part) |

The user sent the dog to C2 once from the window (`run16_photos/C2_goto1.jpg`).

## Run 15: `outputs/real_mission/20261205_213803`

Settings: `scripts/real_mission.py --ip 192.168.0.10 --photo-tour 420` with the defaults of that day's last commit:
12 x 12 m box, the distilled policy alone (no explore first), close photos decide the verdicts. The dog had been
power-cycled in the middle of the room. Labels set by the user in the review window (`run15_labels.json`):

| Piece | Verdict | Surface | Tour photo | User's label |
|---|---|---|---|---|
| C0 | confirmed | wall | found | **vinyl** |
| C1 | confirmed | wall | found | **vinyl** |
| C2 | confirmed | floor | found | **vinyl** |
| C3 | confirmed | floor | found | **vinyl** |
| C4 | confirmed | floor | found | **vinyl** |
| C5 | confirmed | wall | found | **vinyl** |
| C6 | confirmed | wall | found | **vinyl** |
| C10 | unconfirmed | wall | not in the tour | not vinyl |

The user sent the dog to C10 twice and to C1 once from the window (`run15_photos/C10_goto1.jpg`, `C10_goto2.jpg`,
`C1_goto3.jpg`).

## Run 8 (`outputs/real_mission/20261205_194835`), labels given in the chat

User: "Yes C7, C4 and C0 are all the vinyl (blood)." These were the three pieces found in run 8's photo tour.

## Run 21: stopped after 37 s

The first camera recorder hung while starting its encoder (no video). Stopped by hand; no results.

## Run 22, first try: `outputs/real_mission/20261205_225103` (not used)

Stopped with the stop key at 3.7 min after 7 stuck events by a step ladder. The user asked not to use it
("dont use run 22, try again now and make this run 22 record it"). No labels.

## Run 22: `outputs/real_mission/20261205_225554`

Settings as run 20, plus the camera recording (`camera.mp4`). Labels set by the user in the review window
(`run22_labels.json`):

| Piece | Verdict | Surface | Tour photo | User's label |
|---|---|---|---|---|
| C10 | confirmed | floor | found | **vinyl** |
| C4 | confirmed | wall | found | **vinyl** |
| C9 | confirmed | floor | found | **vinyl** |
| C11 | confirmed | floor | found | **vinyl** |
| C0 | confirmed (probable before) | wall | found, 0.61 m off | **vinyl** |
| C1 | confirmed | wall | found | **vinyl** |
| C3 | confirmed | wall | found | **vinyl** |
| C7 | confirmed (probable before) | wall | found, 0.60 m off | **vinyl** |
| C6 | confirmed | wall | skipped (no clear view) | **vinyl** |
| C8 | confirmed | floor | skipped (no clear view) | **vinyl** |
| C13 | confirmed | wall | skipped (no clear view) | **vinyl** |
| C12 | rejected (confirmed before) | floor | not found | not vinyl |
| C2 | rejected (confirmed before) | wall | not found | not vinyl |
| C5 | rejected (confirmed before) | wall | not found | not vinyl |

The user sent the dog to C12 and C5 from the window (`run22_photos/C12_goto1.jpg`, `C5_goto2.jpg`; not found
either). Video: `run22_camera_4x.mp4`, `run22_camera_realtime.mp4`; stills `run22_video_stills.jpg`,
`run22_photo_tour_video_frames.jpg`; GIF `run22_mission_40x.gif`.
