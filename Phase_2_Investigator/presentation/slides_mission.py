"""
slides_mission.py - the crime-dog mission in simulation: the distilled decision policy and the three
multi-room buildings (their mission videos play in the slide; click one to open the MP4).
"""

from engine import *  # noqa: F401,F403
from engine import Gif, Slide, bar, image, open_media, tabs, video_card
from data import fmt

POLICIES = [("phased", "Old: explore -> patrol -> revisit", GRAY),
            ("heuristic", "Tuned heuristic", SKY),
            ("student", "Distilled policy (used on the dog)", AMBER),
            ("teacher (first 60)", "Teacher (knows where the tape is)", VIOLET)]
METRICS = [("minutes", "Mission time (min)", "{:.1f}", False),
           ("tape_confirmed_frac", "Tape confirmed", "{:.0%}", True),
           ("false_confirmed", "False confirmed per mission", "{:.2f}", False),
           ("score", "Score (the training objective)", "{:.1f}", True)]


# ============================================================ 8. distilled policy
class PolicySlide(Slide):
    kicker, title = "Crime-dog mission · simulation", "One decision loop, learned in a fast simulator"
    hints = "1-4: metric   ·   → next slide"
    kicker_color = GREEN

    def enter(self):
        super().enter()
        self.metric, self.rects = 0, []

    def key(self, k):
        if pygame.K_1 <= k <= pygame.K_4:
            self.metric = k - pygame.K_1
            return True
        return False

    def click(self, pos, button):
        for i, r in enumerate(self.rects):
            if inside(pos, r):
                self.metric = i
                return True
        return False

    def draw(self, s):
        P = self.app.context["data"]["policy"]
        held = P["held_out"]
        # left: the four options of every decision, animated
        rrect(s, CARD, (60, 140, 470, 500), 16)
        text(s, "AT EVERY DECISION THE DOG LISTS ITS OPTIONS", (82, 158), 12, FAINT, True)
        cx, cy = 295, 350
        opts = [("frontier", "explore an unknown edge", SKY, (-150, -110)),
                ("viewpoint", "look at unseen floor / wall", VIOLET, (150, -110)),
                ("check", "go close to a likely piece", AMBER, (-150, 110)),
                ("stop", "nothing left worth it", CORAL, (150, 110))]
        pick = int(self.t / 1.6) % 4
        for i, (n, d, col, (dx, dy)) in enumerate(opts):
            p = (cx + dx, cy + dy)
            on = i == pick
            arrow(s, col if on else GRID, (cx + dx * 0.25, cy + dy * 0.25), (cx + dx * 0.72, cy + dy * 0.72), 3 if on else 2, 9)
            rrect(s, CARD2 if on else BG, (p[0] - 80, p[1] - 28, 160, 56), 12)
            draw.rect(s, col, (p[0] - 80, p[1] - 28, 160, 56), 2 if on else 1, border_radius=12)
            text(s, n, (p[0], p[1] - 16), 16, col, True, anchor="midtop")
            text(s, d, (p[0], p[1] + 6), 11, MUTED, anchor="midtop")
        icon(s, "dog", (cx, cy), 64, AMBER)
        para(s, "Teacher: knows where the tape is and tries every option. Student: sees only what the dog sees and "
                "learns the teacher's choice (distillation). Up to 6 frontiers, 4 viewpoints, 4 check spots, or stop.",
             82, 500, 426, 14, MUTED)
        # right: held-out comparison
        x = 560
        self.rects = tabs(s, x, 140, [f"{i + 1} {m[1]}" for i, m in enumerate(METRICS)][:2], self.metric if self.metric < 2 else -1, GREEN, 13)
        r2 = tabs(s, x, 178, [f"{i + 3} {m[1]}" for i, m in enumerate(METRICS[2:])], self.metric - 2 if self.metric >= 2 else -1, GREEN, 13)
        self.rects += r2
        key, lab, f, higher = METRICS[self.metric]
        vals = [held.get(k, {}).get(key) for k, _, _ in POLICIES]
        mx = max([v for v in vals if v is not None] or [1])
        text(s, f"200 HELD-OUT MISSIONS ({'higher' if higher else 'lower'} is better)", (x, 232), 12, FAINT, True)
        for i, ((k, name, col), v) in enumerate(zip(POLICIES, vals)):
            y = 262 + i * 66
            text(s, name, (x, y), 16, TEXT if k == "student" else MUTED, k == "student")
            bar(s, x, y + 26, 560 * self.appear(0.1 * i, 0.8), 18, (v or 0) / mx, col)
            text(s, fmt(v, f), (x + 660, y + 22), 22, col, True, anchor="topright")
        st, ph = held.get("student", {}), held.get("phased", {})
        if st.get("minutes") and ph.get("minutes"):
            faster = 1 - st["minutes"] / ph["minutes"]
            rrect(s, BG_DEEP, (x, 540, 660, 70), 14)
            text(s, f"{faster:.0%} faster than the old three-phase mission", (x + 20, 552), 20, GREEN, True)
            text(s, f"for about the same share of tape confirmed ({fmt(st.get('tape_confirmed_frac'), '{:.1%}')} vs "
                    f"{fmt(ph.get('tape_confirmed_frac'), '{:.1%}')}) and fewer false confirmations",
                 (x + 20, 582), 14, MUTED)
        text(s, "docs/media/mission_policy/distill_v1_results.json · navigation/rl/mission_env.py", (x, 630), 11, FAINT)


# ============================================================ 9. buildings
BUILDINGS = [("s6_apartment_vinyl", "Apartment", "10 x 7 m, 5 rooms", "apartment"),
             ("s7_office_vinyl", "Office floor", "14 x 8 m, corridor + 6 rooms", "office"),
             ("s8_warehouse_vinyl", "Warehouse", "12 x 9 m, rack aisles, lab, office", "warehouse")]


class BuildingsSlide(Slide):
    kicker, title = "Crime-dog mission · simulation", "Three multi-room buildings, the real dog's code path"
    hints = "1-3: building   ·   click the video to open the MP4 (V)   ·   L: 3-D LiDAR map / 2-D map   ·   → next"
    kicker_color = GREEN
    VIDEO = (60, 190, 640, 430)

    def enter(self):
        super().enter()
        self.sel, self.lidar, self.rects, self.t0 = 1, True, [], 0.0

    def _video(self):
        sid, _, _, short = BUILDINGS[self.sel]
        return f"docs/media/buildings_s{sid[1]}_{short}_mission.mp4"

    def key(self, k):
        if pygame.K_1 <= k <= pygame.K_3:
            self.sel, self.t0 = k - pygame.K_1, self.t
        elif k == pygame.K_v:
            open_media(self._video())
        elif k == pygame.K_l:
            self.lidar = not self.lidar
        else:
            return False
        return True

    def click(self, pos, button):
        for i, r in enumerate(self.rects):
            if inside(pos, r):
                self.sel, self.t0 = i, self.t
                return True
        if inside(pos, self.VIDEO):
            open_media(self._video())
            return True
        if inside(pos, (730, 380, 490, 250)):
            self.lidar = not self.lidar
            return True
        return False

    def draw(self, s):
        B = self.app.context["data"]["buildings"]
        self.rects = tabs(s, 60, 140, [f"{i + 1} {b[1]}" for i, b in enumerate(BUILDINGS)], self.sel, GREEN, 15)
        sid, name, size, short = BUILDINGS[self.sel]
        b = B.get(sid, {})
        vr = b.get("video_run") or {}
        gif = Gif(f"docs/media/buildings_s{sid[1]}_{short}_mission.gif")
        video_card(s, self.VIDEO, gif.surface(self.t - self.t0), f"{name} mission ({size})",
                   "left: the dog from above · right: its camera and live map · click: the MP4", self.t,
                   inside(mouse(), self.VIDEO))
        x = 730
        tiles = [(f"{b.get('confirmed', 'n/a')}/{b.get('marks', 'n/a')}", "vinyl pieces\nconfirmed", GREEN),
                 (fmt(b.get("false_confirmed"), "{}"), "false\nconfirmed", TEAL),
                 (fmt(b.get("floor_mapped_frac"), "{:.0%}"), "floor\nmapped", SKY),
                 (fmt(b.get("mission_min"), "{:.1f}"), "mission\nminutes", AMBER)]
        for i, (v, lab, col) in enumerate(tiles):
            xx = x + i * 124
            rrect(s, CARD, (xx, 190, 114, 104), 14)
            text(s, v, (xx + 12, 200), 28, col, True)
            for j, ln in enumerate(lab.split("\n")):
                text(s, ln, (xx + 12, 242 + j * 17), 12, MUTED)
        text(s, f"{fmt(b.get('collisions'), '{}')} collisions · {fmt(b.get('path_m'), '{:.0f}')} m walked · "
                f"video run: {fmt(vr.get('confirmed'), '{}')}/{fmt(vr.get('marks'), '{}')} confirmed",
             (x, 310), 14, MUTED)
        text(s, "Red vinyl on floors and walls in every room, plus red objects that are not vinyl.", (x, 336), 14, MUTED)
        rrect(s, BG_DEEP, (730, 380, 490, 250), 14)
        image(s, f"docs/media/buildings_s{sid[1]}_{'lidar3d' if self.lidar else 'map'}.png", (738, 388, 474, 216))
        text(s, "3-D LiDAR map (L: the mission's 2-D map)" if self.lidar else "the mission's 2-D map (L: 3-D LiDAR map)",
             (742, 608), 12, FAINT)
        text(s, "docs/media/buildings/summary.json, video_run_*_result.json", (60, 640), 11, FAINT)
