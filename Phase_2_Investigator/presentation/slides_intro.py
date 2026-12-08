"""
slides_intro.py - title (the final run playing), the project's journey, and how a mission works.
"""

from engine import *  # noqa: F401,F403
from engine import Gif, Slide, open_media, video_card
from data import RUNS, fmt

RUN22_GIF = f"{RUNS}/run22_mission_40x.gif"
RUN22_4X = f"{RUNS}/run22_camera_4x.mp4"
RUN22_RT = f"{RUNS}/run22_camera_realtime.mp4"
RUN22_YOUTUBE = "https://youtu.be/3Uly4_MtCnQ"     # the whole run, uploaded by the user


# ============================================================ 1. title
class TitleSlide(Slide):
    deep = True
    hints = "Click the video to play it (V)   ·   Y: on YouTube   ·   → next slide   ·   F fullscreen   ·   Esc quit"
    VIDEO = (650, 120, 580, 400)

    def key(self, k):
        if k == pygame.K_v:
            open_media(RUN22_4X)
            return True
        if k == pygame.K_y:
            open_media(RUN22_YOUTUBE)
            return True
        return False

    def click(self, pos, button):
        if inside(pos, self.VIDEO):
            open_media(RUN22_4X)
            return True
        return False

    def draw(self, s):
        D = self.app.context["data"]
        r22 = D["run22"]
        a = self.appear(0)
        text(s, "ENG 6010 · AI IN ROBOTICS · FINAL PROJECT", (60, 70), 16, AMBER, True, alpha=int(255 * a))
        text(s, "A Unitree Go2", (58, 104), 52, TEXT, True, alpha=int(255 * a))
        text(s, "crime-scene investigator", (58, 162), 44, TEXT, True, alpha=int(255 * a))
        para(s, "The dog is put down in a room it has never seen. It maps the room with its LiDAR, finds the "
                "evidence (red vinyl pieces standing in for blood marks), checks every piece with a close photo, "
                "never comes closer than 10 cm to anything, and walks back to where it started.",
             60, 244, 560, 18, MUTED, alpha=int(255 * self.appear(0.3)))
        # the final run's headline numbers
        tiles = [(f"{r22.get('confirmed_vinyl', 'n/a')} / {r22.get('confirmed', 'n/a')}", "confirmed pieces that\nwere really vinyl", GREEN),
                 (f"{r22.get('confirmed_not_vinyl', 'n/a')}", "false\nconfirmations", TEAL),
                 (f"{fmt(r22.get('minutes'), '{:.1f}')} min", "whole mission,\nno human help", SKY),
                 (f"{fmt(r22.get('back_at_start_m'), '{:.2f}')} m", "back at its start\nafter the search", VIOLET)]
        for i, (v, lab, col) in enumerate(tiles):
            x = 60 + i * 142
            al = int(255 * self.appear(0.5 + 0.12 * i))
            rrect(s, CARD, (x, 404, 130, 112), 14, alpha=al)
            text(s, v, (x + 14, 416), 28, col, True, alpha=al)
            for j, ln in enumerate(lab.split("\n")):
                text(s, ln, (x + 14, 458 + j * 17), 13, MUTED, alpha=al)
        text(s, "Final run on the real Go2 (run 22, 5 Dec 2026)  ·  every number on these slides is read from "
                "the project's result files", (60, 540), 13, FAINT)
        # the run itself, playing (40x), click for the 4x video
        gif = Gif(RUN22_GIF)
        hover = inside(mouse(), self.VIDEO)
        video_card(s, self.VIDEO, gif.surface(self.t), "Run 22 through the dog's own camera (40x)",
                   "click: the 4x video (3 min)  ·  Y: the whole run on YouTube", self.t, hover)
        # four parts of the project
        parts = [("Stage A", "simulated crime scene + bloodstain analysis", AMBER),
                 ("Stage R", "the dog maps the room and tags zones", SKY),
                 ("Stage C", "simulated stain search, keep-out, close-ups", VIOLET),
                 ("Crime-dog mission", "simulation, then the real Go2", GREEN)]
        x = 60
        for i, (n, d, col) in enumerate(parts):
            al = int(255 * self.appear(0.9 + 0.1 * i))
            w = 280
            rrect(s, CARD, (x, 580, w, 76), 12, alpha=al)
            draw.rect(s, col, (x, 580, 6, 76), border_radius=3)
            text(s, n, (x + 18, 592), 17, col, True, alpha=al)
            para(s, d, x + 18, 616, w - 30, 13, MUTED, alpha=al)
            x += w + 13


# ============================================================ 2. journey
STEPS = [
    ("Test 1", "Talk to the real dog", "go2_stream/", SKY,
     ["Ethernet + DDS link to the Go2: camera, L1 LiDAR, odometry.",
      "Keyboard teleop with speed caps, a dead-man and StopMove on exit.",
      "Every later stage reuses this link and its safety rules."]),
    ("Test 2", "Learn in simulation", "Test2/", VIOLET,
     ["Q2: 36 simulated runs, 17,123 zone-labelled frames.",
      "Q1: ResNet18 zone classifier, 0.882 test accuracy; 0.814 on a held-out real lab session.",
      "Q3: PPO evidence search on the MuJoCo Go2. (Numbers: Test2/README.md.)"]),
    ("Stage A", "A crime scene with physics", "sim_env/, analysis/bpa/", AMBER,
     ["Droplets fly with gravity and drag and land on the real meshes.",
      "Five hand-made scenarios with mannequins and red distractors.",
      "Bloodstain-pattern analysis: angle, direction, area of origin, mechanism."]),
    ("Stage R", "The dog maps the room", "mapping/, real_robot/", SKY,
     ["LiDAR exploration + camera zone votes from every heading.",
      "Relocalise by scan matching, then go to a zone on its own map.",
      "Fixes Test 2's 'camera sees where it faces, not where it stands'."]),
    ("Stage C", "Search the scene (sim)", "perception/, scripts/investigate.py", VIOLET,
     ["CPU stain detector that ignores same-red distractors.",
      "Evidence map, keep-out layer, close-up tour, scene report.",
      "Mechanism right in every analysed group of the full missions."]),
    ("Mission", "One decision loop", "navigation/mission_policy.py", GREEN,
     ["Explore, look, check a likely piece, or stop: one policy picks.",
      "Distilled in a fast whole-mission simulator; 3 multi-room buildings.",
      "The real dog's code path runs against the simulator first."]),
    ("Real dog", "5 Dec 2026: 22 runs", "real/, scripts/real_mission.py", CORAL,
     ["12 full runs + 13 short test runs in one lab room, over Wi-Fi.",
      "Each run changed one thing: box size, close photo decides, orange rule, escape.",
      "Run 22: 11 confirmed, all 11 vinyl, on video."]),
]


class JourneySlide(Slide):
    kicker, title = "The project", "From streaming video to a crime-scene dog"
    hints = "Click a step (or press 1-7) for what was built   ·   → next slide"

    def enter(self):
        super().enter()
        self.sel = len(STEPS) - 1

    def key(self, k):
        if pygame.K_1 <= k <= pygame.K_7:
            self.sel = k - pygame.K_1
            return True
        return False

    def click(self, pos, button):
        for i in range(len(STEPS)):
            if inside(pos, (60 + i * 166, 150, 150, 150)):
                self.sel = i
                return True
        return False

    def draw(self, s):
        y0 = 150
        draw.line(s, GRID, (90, y0 + 58), (90 + 6 * 166, y0 + 58), 3)
        prog = min(1.0, self.t / 2.0)
        draw.line(s, AMBER, (90, y0 + 58), (90 + 6 * 166 * ease(prog), y0 + 58), 3)
        for i, (n, sub, _, col, _) in enumerate(STEPS):
            x = 60 + i * 166
            on = i == self.sel
            a = self.appear(0.15 * i)
            circle(s, col if on else CARD2, (x + 30, y0 + 58), 20 if on else 14)
            text(s, str(i + 1), (x + 30, y0 + 58), 15, BG if on else TEXT, True, anchor="center", alpha=int(255 * a))
            text(s, n, (x, y0), 18, col, True, alpha=int(255 * a))
            text(s, sub, (x, y0 + 92), 13, TEXT if on else MUTED, on, alpha=int(255 * a))
        n, sub, where, col, lines = STEPS[self.sel]
        rrect(s, CARD, (60, 300, 1160, 300), 18)
        draw.rect(s, col, (60, 300, 8, 300), border_radius=4)
        text(s, f"{n.upper()}  ·  {sub}", (92, 324), 26, col, True)
        text(s, where, (92, 362), 14, FAINT, mono=True)
        y = 400
        for ln in lines:
            circle(s, col, (100, y + 11), 4)
            y = para(s, ln, 116, y, 1060, 19, TEXT) + 12
        text(s, "Each stage is a folder in the repository; later stages import the earlier ones (Test 2 is frozen, never changed).",
             (92, 566), 14, MUTED)


# ============================================================ 3. how a mission works
BLOCKS = [
    # (label, sub, x, y, color, detail)
    ("Camera", "1280 x 720", 70, 150, SKY,
     "The Go2's front camera over Wi-Fi (WebRTC). A background recorder also writes the whole run to camera.mp4."),
    ("LiDAR + odometry", "L1 voxel map", 70, 260, SKY,
     "The LiDAR voxel map becomes a planar scan and a 5 cm log-odds occupancy grid; the search stays in a 12 x 12 m box."),
    ("Red-vinyl detector", "colour rules, 960 x 540", 300, 150, VIOLET,
     "Red regions on the floor and walls within 2.5 m, placed in the world with the calibrated floor plane or the map's walls."),
    ("Object tracks", "sightings -> pieces", 530, 150, VIOLET,
     "Sightings are grouped into tracks; a track seen up close (1.6 m or less) and vinyl-like from 2 viewpoints is confirmed on the way past."),
    ("Occupancy grid", "5 cm cells", 300, 260, SKY,
     "What is free, what is an obstacle and what is still unknown; frontiers are the edges of the unknown."),
    ("Decision loop", "distilled policy", 760, 205, AMBER,
     "At every decision: up to 6 frontiers, 4 viewpoints, 4 check spots, or stop. A small network distilled in simulation picks one."),
    ("Planner + 10 cm guard", "every command checked", 990, 205, CORAL,
     "Paths on the grid with pure pursuit; every motion command is checked against the latest LiDAR points: never closer than 10 cm."),
    ("Verify + orange rule", "confirmed / rejected", 300, 420, GREEN,
     "Candidates get photos, viewpoints, hit ratio, size, colour and vinyl similarity. Median hue above 4.5 is rejected first (orange)."),
    ("Photo tour", "the close photo decides", 530, 420, GREEN,
     "The dog walks to about 1-1.5 m from each piece and takes a photo: found in it, confirmed; not found, rejected."),
    ("Review window", "the user labels", 760, 420, GREEN,
     "Every piece's photo, the map and the dog's live position; the user labels each one and can send the dog back for a new photo."),
    ("Walk back", "to the start", 990, 420, GREEN,
     "The dog plans a path back to where it started; built-in avoidance is switched back on at the end."),
]
LINKS = [(0, 2), (2, 3), (1, 4), (3, 5), (4, 5), (5, 6), (5, 7), (7, 8), (8, 9), (9, 10)]


class SystemSlide(Slide):
    kicker, title = "How a mission works", "One loop on the real dog: see, track, decide, move, verify"
    hints = "Click a block for what it does   ·   → next slide"

    def enter(self):
        super().enter()
        self.sel = 5

    def click(self, pos, button):
        for i, b in enumerate(BLOCKS):
            if inside(pos, (b[2], b[3], 200, 72)):
                self.sel = i
                return True
        return False

    def draw(self, s):
        for a, b in LINKS:
            A, B = BLOCKS[a], BLOCKS[b]
            p1 = (A[2] + 200, A[3] + 36) if B[2] > A[2] else (A[2] + 100, A[3] + 72)
            p2 = (B[2], B[3] + 36) if B[2] > A[2] else (B[2] + 100, B[3])
            if B[3] > A[3] + 100 and abs(B[2] - A[2]) < 10:
                p1, p2 = (A[2] + 100, A[3] + 72), (B[2] + 100, B[3])
            arrow(s, GRID, p1, p2, 2, 8)
            f = (self.t * 0.6 + a * 0.13) % 1.0
            circle(s, AMBER, (lerp(p1[0], p2[0], f), lerp(p1[1], p2[1], f)), 3)
        # verify chain starts when the policy says stop
        arrow(s, GRID, (860, 277), (400, 420), 2, 8)
        text(s, "stop", (600, 352), 13, FAINT, True)
        for i, (lab, sub, x, y, col, _) in enumerate(BLOCKS):
            on = i == self.sel
            a = self.appear(0.06 * i)
            rrect(s, CARD2 if on else CARD, (x, y, 200, 72), 12, alpha=int(255 * a))
            draw.rect(s, col, (x, y, 200, 72), 2 if on else 1, border_radius=12)
            text(s, lab, (x + 14, y + 12), 16, TEXT, True, alpha=int(255 * a))
            text(s, sub, (x + 14, y + 40), 13, col, alpha=int(255 * a))
        lab, sub, _, _, col, det = BLOCKS[self.sel]
        rrect(s, BG_DEEP, (60, 530, 1160, 120), 16)
        text(s, lab.upper(), (84, 548), 14, col, True)
        para(s, det, 84, 574, 1110, 19, TEXT)
        text(s, "Code: real/go2_session.py · perception/poi_detector.py · analysis/tracks.py · "
                "navigation/mission_policy.py · analysis/verify.py · navigation/photo_tour.py · analysis/review_gui.py",
             (84, 628), 12, FAINT)
