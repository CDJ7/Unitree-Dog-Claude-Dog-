# Unitree-Dog-Claude-Dog-
Store the files needed to run the Unitree Go2

## Test 2 (ENG 6010): Go2 crime-scene search dog

A simulated Unitree Go2 walks through a MuJoCo crime scene, records a multi-sensor dataset (Q2), recognises
which zone of the scene it is in from its camera (Q1, ResNet18), and learns an evidence-search policy with PPO
that is deployed on the full MuJoCo Go2 (Q3). Write-up, results and reproduction commands:
[Test2/README.md](Test2/README.md).


## Phase 2: crime-scene investigator, now on the real dog

[Phase_2_Investigator/](Phase_2_Investigator/README.md):
- **Simulation (Stage A):** the Go2 searches simulated crime scenes with bloodstain physics.
- **Real dog (Stage R, in progress):** the Go2 explores the lab on its own, builds a LiDAR map, tags each
  part with a zone (lab_1, lab_2, open_area, shelves) and walks to the zone you ask for. Terminal-only
  walkthrough for the Linux laptop: [Phase_2_Investigator/real_robot/README.md](Phase_2_Investigator/real_robot/README.md).

**Crime-dog mission (red vinyl search, simulator + real Go2 over Wi-Fi):**
The Go2 maps unknown rooms with its LiDAR, finds the points of interest (red vinyl / tape pieces standing in for
evidence, on floors and walls), checks them up close and reports where they are, while never coming closer than
10 cm to anything. It runs on the real dog over Wi-Fi (`Phase_2_Investigator/scripts/real_mission.py`) and in a
MuJoCo simulator with the same code path.

- **First fully successful real-dog run (run 15, 5 Dec 2026):** in a 12 x 12 m box around its start, the Go2
  confirmed **7 pieces and all 7 were red vinyl** (4 on cabinet walls, 3 on the floor), **0 false
  confirmations** (user's labels). The policy made close checks of promising pieces while exploring (4.5 min);
  a photo tour then photographed every confirmed piece from 1.15-1.42 m and found each one in its photo (74.5 s);
  the user labelled the photos in the review window and the dog walked back to within 0.26 m of its start
  (11.1 min in all). Results: [run 15](Phase_2_Investigator/docs/crime_mapping.md#run-15-a-12-x-12-m-box-the-policys-own-checks-close-photos-decide-2026-12-05),
  files in [`docs/media/real_runs/20261205/`](Phase_2_Investigator/docs/media/real_runs/20261205/labels.md).

  ![Run 15: every confirmed piece in its close photo](Phase_2_Investigator/docs/media/real_runs/20261205/run15_photo_tour_sheet.jpg)

- **Mission policy:** one decision loop (explore, look, check a likely piece, or stop) driven by a policy distilled
  in a whole-mission simulator. 40 % faster than the old explore -> patrol -> revisit mission for the same share
  of pieces found ([navigation/README.md](Phase_2_Investigator/navigation/README.md#mission-policy-one-decision-loop-mission_policypy-rl)).
- **Multi-room simulator buildings:** an apartment, an office floor and a warehouse, each with red vinyl pieces in
  every room and red objects that are not vinyl; every run writes a 3-D LiDAR map with the points of interest
  ([Phase_2_Investigator/README.md](Phase_2_Investigator/README.md#multi-room-buildings-scenarios-6-8)).
- **Video of a whole mission** (the office floor, 4.5 min, sped up below; full MP4:
  [buildings_s7_office_mission.mp4](Phase_2_Investigator/docs/media/buildings_s7_office_mission.mp4)):

  ![Office mission](Phase_2_Investigator/docs/media/buildings_s7_office_mission.gif)
- Details, results and limitations: [Phase_2_Investigator/docs/crime_mapping.md](Phase_2_Investigator/docs/crime_mapping.md).
