"""
slides_closing.py - what the real dog taught us (and what is still open), and the results at a glance.
"""

from engine import *  # noqa: F401,F403
from engine import Slide, image, open_media
from data import RUNS, fmt
from slides_intro import RUN22_4X, RUN22_YOUTUBE

LESSONS = [
    ("The close photo is the best judge", "eye", GREEN,
     "From 2-3.5 m a piece can be placed 0.5-1.3 m off and looks faded; from about 1.2 m the photo either shows it "
     "or not. From run 15 on, every piece the tour did not find (and the user labelled) was not vinyl.",
     f"{RUNS}/run22_photo_tour_video_frames.jpg"),
    ("Mix checks into exploring", "route", SKY,
     "Exploring the whole room first mapped faster, but confirmed pieces from passing glances (run 9: 2 of 4 were "
     "not vinyl). One decision loop with close checks along the way fixed it.",
     f"{RUNS}/full_runs_maps.jpg"),
    ("Colour still matters", "warn", AMBER,
     "The lab has orange parts red enough for a simple red test. The orange rule (median hue above 4.5) removed "
     "8-20 candidates per run from run 17 on. Orange behind glass (hue 3) still slipped through once.",
     f"{RUNS}/run17_orange_rejected_C4_C5.jpg"),
    ("Thin things are hard for the LiDAR", "ban", CORAL,
     "Most stuck events were next to a step ladder, chair legs or people's legs. The dog backs off and picks another "
     "goal; after run 18 the planner widens its escape when boxed in, so it does not give up.",
     f"{RUNS}/run22_video_stills.jpg"),
    ("Never carry the dog", "dog", VIOLET,
     "Its odometry keeps counting from where it was: a carried dog starts with the wrong pose and smears the map "
     "(runs 14 and 19). Drive it with the remote or power-cycle it.",
     f"{RUNS}/run22_lidar_map.png"),
    ("Record everything", "film", TEAL,
     "The camera video showed at once that the step ladder caused the stuck events. Every run keeps its log, "
     "map, photos, verdicts and the user's labels, so every number here traces back to a file.",
     f"{RUNS}/run22_video_stills.jpg"),
]
OPEN = ["One room, one day: positions judged from photos, not tape-measured.",
        "Colour separates vinyl from clutter; the orange rule has one hue step of margin.",
        "Pieces with no clear view keep the search's verdict (3 in run 22).",
        "Real bloodstain analysis needs a sharper close-up camera than the Go2's."]


# ============================================================ 13. lessons
class LessonsSlide(Slide):
    kicker, title = "What the real dog taught us", "Six lessons from twenty-two runs"
    hints = "Click a lesson (or 1-6) for the evidence   ·   → next slide"
    kicker_color = AMBER

    def enter(self):
        super().enter()
        self.sel = 0

    def key(self, k):
        if pygame.K_1 <= k <= pygame.K_6:
            self.sel = k - pygame.K_1
            return True
        return False

    def click(self, pos, button):
        for i in range(len(LESSONS)):
            if inside(pos, (60, 140 + i * 66, 520, 58)):
                self.sel = i
                return True
        return False

    def draw(self, s):
        for i, (name, ic, col, _, _) in enumerate(LESSONS):
            y = 140 + i * 66
            on = i == self.sel
            a = int(255 * self.appear(0.08 * i))
            rrect(s, CARD2 if on else CARD, (60, y, 520, 58), 12, alpha=a)
            if on:
                draw.rect(s, col, (60, y, 520, 58), 2, border_radius=12)
            icon(s, ic, (92, y + 29), 36, col)
            text(s, f"{i + 1}. {name}", (124, y + 17), 18, TEXT if on else MUTED, on, alpha=a)
        name, _, col, body, rel = LESSONS[self.sel]
        px = 610
        rrect(s, CARD, (px, 140, 610, 386), 16)
        image(s, rel, (px + 16, 156, 578, 230))
        text(s, name.upper(), (px + 20, 402), 14, col, True)
        para(s, body, px + 20, 426, 570, 16, TEXT)
        rrect(s, BG_DEEP, (60, 546, 1160, 104), 14)
        text(s, "STILL OPEN", (84, 558), 12, FAINT, True)
        for j, ln in enumerate(OPEN):
            text(s, "·  " + ln, (84 + (j % 2) * 570, 582 + (j // 2) * 28), 14, MUTED)


# ============================================================ 14. closing
class ClosingSlide(Slide):
    deep = True
    hints = "V: play the final run again   ·   Y: the full run on YouTube   ·   Esc to quit"

    def key(self, k):
        if k == pygame.K_v:
            open_media(RUN22_4X)
            return True
        if k == pygame.K_y:
            open_media(RUN22_YOUTUBE)
            return True
        return False

    def draw(self, s):
        D = self.app.context["data"]
        r22, T, B, R = D["run22"], D["real_totals"], D["bpa"], D["stage_r"]
        st = D["policy"]["held_out"].get("student", {})
        ph = D["policy"]["held_out"].get("phased", {})
        bl = D["buildings"]
        conf = sum((b.get("confirmed") or 0) for b in bl.values())
        marks = sum((b.get("marks") or 0) for b in bl.values())
        text(s, "RESULTS AT A GLANCE", (640, 70), 16, AMBER, True, anchor="center")
        text(s, "A crime-scene dog that works on the real Go2", (640, 104), 42, TEXT, True, anchor="center")
        rows = [
            ("Real Go2, final run", f"{r22.get('confirmed_vinyl')} / {r22.get('confirmed')} confirmed were vinyl, "
             f"{r22.get('confirmed_not_vinyl')} false, back within {fmt(r22.get('back_at_start_m'), '{:.2f}')} m", GREEN),
            ("Real Go2, final settings", f"{T['from15_vinyl']} of {T['from15_confirmed']} confirmed vinyl (runs 15-22); "
             f"{T['from17_vinyl']} of {T['from17_confirmed']} with the orange rule", GREEN),
            ("Mission policy (sim)", f"{fmt(st.get('minutes'), '{:.1f}')} min vs {fmt(ph.get('minutes'), '{:.1f}')} min "
             "for the old three-phase mission, same share found", AMBER),
            ("Three buildings (sim)", f"{conf} of {marks} vinyl pieces confirmed, 0 false, 0 collisions", AMBER),
            ("Stage R (sim)", f"{R['goals_right']}/{R['goals_total']} zone goals right; go-to-zone "
             f"{R['goto_arrived']}/{R['goto_total']}; relocalised {R['reloc_arrived']}/{R['reloc_total']}", SKY),
            ("Bloodstain analysis", f"impact angle {fmt(B['alpha_med'], '{:.1f}°')} median; origin "
             f"{fmt(B['origin_gravity'], '{:.2f} m')}; mechanism {fmt(B['mech_test'], '{:.2f}')}", VIOLET),
        ]
        for i, (k, v, col) in enumerate(rows):
            y = 170 + i * 66
            a = int(255 * self.appear(0.12 * i))
            rrect(s, CARD, (120, y, 1040, 56), 12, alpha=a)
            draw.rect(s, col, (120, y, 8, 56), border_radius=4)
            text(s, k, (148, y + 17), 18, col, True, alpha=a)
            text(s, v, (430, y + 18), 17, TEXT, alpha=a)
        text(s, "Thank you  ·  questions?", (640, 586), 34, TEXT, True, anchor="center")
        text(s, "github.com/CDJ7/Unitree-Dog-Claude-Dog-  ·  the final run: youtu.be/3Uly4_MtCnQ",
             (640, 632), 15, MUTED, anchor="center")
