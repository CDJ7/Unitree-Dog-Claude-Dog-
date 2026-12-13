# Unitree-Dog-Claude-Dog-
Store the files needed to run the Unitree Go2

## Phase 1 / Test 1 (ENG 6010): the Go2 streams, drives, sees and maps

Camera and LiDAR streaming from the real Go2 EDU, keyboard teleop with a dead-man and speed caps, YOLO objects with
LiDAR distances, a MuJoCo room running the same pipeline, an object map scored against the simulator (median 3-D error
0.08 m), and a first approach-and-act mission in simulation (14-20 Oct 2026). Everything about Phase 1, for reference:
[Phase_1_Go2_Stream/](Phase_1_Go2_Stream/README.md); its code is [go2_stream/](go2_stream/README.md), which Test 2 and
Phase 2 still use.

## Test 2 (ENG 6010): Go2 crime-scene search dog

A simulated Unitree Go2 walks through a MuJoCo crime scene, records a multi-sensor dataset (Q2), recognises
which zone of the scene it is in from its camera (Q1, ResNet18), and learns an evidence-search policy with PPO
that is deployed on the full MuJoCo Go2 (Q3). Write-up, results and reproduction commands:
[Test2/README.md](Test2/README.md).


## Phase 2: crime-scene investigator, on the real dog

[Phase_2_Investigator/](Phase_2_Investigator/README.md) takes the crime-scene dog from simulation to the real
Unitree Go2. The dog is put down in a room it has never seen, maps it with its LiDAR, finds the evidence (red vinyl
pieces standing in for blood marks, on floors and cabinet sides), checks every piece with a close photo, never
comes closer than 10 cm to anything, and walks back to where it started.

![The real Go2's final run through its own camera, 40x speed](Phase_2_Investigator/docs/media/real_runs/20261205/run22_mission_40x.gif)

*The real Go2's final run (run 22, 5 Dec 2026) from its own front camera at 40x speed: the search, the photo tour
of every piece it found, the review window and the walk back. 4x-speed video:
[run22_camera_4x.mp4](Phase_2_Investigator/docs/media/real_runs/20261205/run22_camera_4x.mp4).
**Full run on YouTube: <https://youtu.be/3Uly4_MtCnQ>***

**Results on the real dog** (one lab room, 5 Dec 2026; the user placed the pieces and labelled every photo):
- **Final run (run 22):** **11 pieces confirmed, all 11 red vinyl, 0 false**, and every piece the user labelled
  vinyl was confirmed. 50 candidates from 973 sightings, 20 orange things rejected, 12.3 min, back within 0.19 m
  of its start. The whole run is on video, with a step-by-step walkthrough:
  [section 8.3](Phase_2_Investigator/README.md#83-the-final-run-on-video-run-22).
- **First fully successful run (run 15):** 7 confirmed, all 7 vinyl.
- **All 12 full runs** (and the 13 short test runs, kept separately), with a chart, every run's LiDAR map and what
  each run changed: [section 8.4](Phase_2_Investigator/README.md#84-every-full-run-on-the-real-dog). From run 15 on
  (the final settings) 44 of 47 confirmed pieces were vinyl; with the orange rule (runs 17-22), 32 of 33.

  ![Run 22: every piece in its close photo](Phase_2_Investigator/docs/media/real_runs/20261205/run22_photo_tour_sheet.jpg)

**How it works** ([section 8.1](Phase_2_Investigator/README.md#81-how-a-mission-works)): one decision loop
(explore a frontier, look at unseen floor or wall, check a likely piece up close, or stop) driven by a small
policy distilled in a whole-mission simulator; a red-vinyl detector on the camera; object tracks; verdict rules,
including an orange rule; a photo tour where the close photo decides; a review window; and a camera recorder.

**In simulation first** ([section 8.2](Phase_2_Investigator/README.md#82-in-simulation-first)):
- the mission policy is 40 % faster than the old explore -> patrol -> revisit mission for the same share of
  pieces found (200 held-out missions);
- three multi-room buildings (apartment, office floor, warehouse) with red vinyl in every room and red objects that
  are not vinyl: 19 of 23 pieces confirmed, 0 false, 0 collisions, with a 3-D LiDAR map of each and videos of whole
  missions:

  ![Office mission](Phase_2_Investigator/docs/media/buildings_s7_office_mission.gif)

**Final report and presentation:** [`FINAL_REPORT.md`](Phase_2_Investigator/FINAL_REPORT.md)
([Word](Phase_2_Investigator/Final_Report.docx), [PDF](Phase_2_Investigator/Final_Report.pdf)) and an interactive Python slideshow,
[`Phase_2_Investigator/presentation/`](Phase_2_Investigator/presentation/README.md)
(`./run_presentation.sh`; the videos play in the slides, click one to open the MP4).

**Also in Phase 2:** a simulated crime scene with bloodstain physics and bloodstain-pattern analysis (Stage A), the
dog building its own zone map (Stage R), and the full simulated crime-scene search with keep-out and close-ups
(Stage C). The real-dog commands: [real_robot/README.md](Phase_2_Investigator/real_robot/README.md). Every run in
detail: [docs/crime_mapping.md](Phase_2_Investigator/docs/crime_mapping.md).
