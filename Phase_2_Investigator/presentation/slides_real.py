"""
slides_real.py - the real Go2 on 5 Dec 2026: every full run, the final run on video, and its photo tour.
"""

import os

from engine import *  # noqa: F401,F403
from engine import Gif, Slide, bar, image, media_path, open_media, video_card
from data import RUNS, fmt
from slides_intro import RUN22_4X, RUN22_GIF, RUN22_RT, RUN22_YOUTUBE

# what each run tried and what it taught (README section 8.4, "What each run changed")
CHANGES = {
    1: ("8 x 8 m box; distilled policy, 10 cm guard",
        "Two floor pieces side by side merged and were rejected; a red-orange rail part was confirmed; 2 pieces outside the box. -> split floor regions, bigger box."),
    2: ("12 x 10 m box", "6 of 6 confirmed were vinyl, but the dog only covered the aisle between two cabinet rows (gaps need ~0.6 m)."),
    3: ("explore everything reachable", "A wall sweep and fixed boxes did not get past the cabinets; many stuck events."),
    8: ("+ wall sweep, photo tour", "-> whole-room map, explore first, camera check on the LiDAR map, photo tour, review window, walk back."),
    9: ("whole room, explore first, camera check, review window",
        "Exploring first confirmed pieces from passing glances: 2 of 4 confirmed were not vinyl. Kept the photo tour and review."),
    10: ("as run 9", "Runs 11-14 (short) carried earlier maps over: worse. -> 12 x 12 m box, the policy alone, the close photo decides."),
    15: ("12 x 12 m box, policy alone, close photos decide", "FIRST FULLY SUCCESSFUL RUN: 7 of 7 confirmed pieces were vinyl. Kept as the standard."),
    16: ("as run 15", "An orange rail part was confirmed (it is in its close photo too). -> ORANGE RULE: median hue above 4.5 is rejected."),
    17: ("+ orange rule", "The orange rule rejected 8 candidates, the rail part among them; 4 of 4 confirmed vinyl."),
    18: ("new vinyl pieces", "Boxed in on the photo tour: every path planned as blocked. -> planner escape widens 0.35 -> 0.6 -> 0.9 m."),
    20: ("+ planner escape when boxed in", "10 of 11 vinyl; orange items behind glass (hue 3) passed the colour rule (one hue step of margin)."),
    22: ("+ camera recording (final run)", "11 of 11 confirmed were vinyl, 0 false; the whole run on video."),
}


# ============================================================ 10. every full run
class RealRunsSlide(Slide):
    kicker, title = "The real Go2 · 5 Dec 2026", "Twelve full runs, one change at a time"
    hints = "Click a run (or ← → keys: A / D) for its map and what it changed   ·   → next slide"
    kicker_color = CORAL
    CHART = (60, 150, 640, 330)

    def enter(self):
        super().enter()
        runs = self.app.context["data"]["runs"]
        self.sel = len(runs) - 1

    def key(self, k):
        n = len(self.app.context["data"]["runs"])
        if k == pygame.K_a:
            self.sel = (self.sel - 1) % n
        elif k == pygame.K_d:
            self.sel = (self.sel + 1) % n
        else:
            return False
        return True

    def click(self, pos, button):
        runs = self.app.context["data"]["runs"]
        x, y, w, h = self.CHART
        bw = (w - 40) / max(1, len(runs))
        if inside(pos, self.CHART):
            i = int((pos[0] - x - 30) / bw)
            if 0 <= i < len(runs):
                self.sel = i
                return True
        return False

    def draw(self, s):
        D = self.app.context["data"]
        runs, T = D["runs"], D["real_totals"]
        x, y, w, h = self.CHART
        rrect(s, CARD, (x, y - 10, w, h + 70), 16)
        top = max(r["confirmed"] for r in runs) + 1
        base = y + h - 20
        sc = (h - 60) / top
        bw = (w - 40) / len(runs)
        for g in range(0, top + 1, 2):
            yy = base - g * sc
            draw.line(s, GRID, (x + 26, yy), (x + w - 14, yy), 1)
            text(s, str(g), (x + 20, yy), 11, FAINT, anchor="midright")
        for i, r in enumerate(runs):
            bx = x + 30 + i * bw
            grow = self.appear(0.05 * i, 0.7)
            v = r.get("confirmed_vinyl") or 0
            nv = r.get("confirmed_not_vinyl") or 0
            unl = r["confirmed"] - v - nv
            yy = base
            for val, col in ((v, GREEN), (nv, CORAL), (unl, AMBER)):
                hh = val * sc * grow
                if hh > 0:
                    draw.rect(s, col, (bx + 6, yy - hh, bw - 12, hh), border_radius=3)
                yy -= hh
            on = i == self.sel
            if on:
                draw.rect(s, TEXT, (bx + 2, y + 6, bw - 4, h - 22), 1, border_radius=6)
            text(s, str(r["run"]), (bx + bw / 2, base + 8), 13, TEXT if on else MUTED, on, anchor="midtop")
        # minutes as a line
        pts = [(x + 30 + i * bw + bw / 2, base - r["minutes"] / 13.0 * (h - 60)) for i, r in enumerate(runs)]
        draw.lines(s, SKY, False, pts, 2)
        for p in pts:
            circle(s, SKY, p, 3)
        text(s, "confirmed pieces:", (x + 26, base + 34), 12, FAINT)
        for j, (lab, col) in enumerate([("vinyl (user's label)", GREEN), ("not vinyl", CORAL),
                                        ("not labelled", AMBER), ("run length (min)", SKY)]):
            xx = x + 130 + j * 128
            draw.rect(s, col, (xx, base + 37, 10, 10), border_radius=2)
            text(s, lab, (xx + 16, base + 34), 12, MUTED)
        # totals
        yy = 552
        rrect(s, BG_DEEP, (60, yy, 640, 84), 14)
        text(s, f"{T['from15_vinyl']} of {T['from15_confirmed']}", (84, yy + 14), 30, GREEN, True)
        text(s, "confirmed pieces were vinyl from run 15 on", (84, yy + 52), 13, MUTED)
        text(s, f"{T['from17_vinyl']} of {T['from17_confirmed']}", (400, yy + 14), 30, GREEN, True)
        text(s, "with the orange rule (runs 17-22)", (400, yy + 52), 13, MUTED)
        # the selected run
        r = runs[self.sel]
        settings, lesson = CHANGES.get(r["run"], ("", ""))
        px = 730
        rrect(s, CARD, (px, 140, 490, 496), 16)
        text(s, f"RUN {r['run']}", (px + 22, 156), 14, CORAL, True)
        text(s, settings, (px + 22, 178), 16, TEXT, True)
        rel = f"{RUNS}/run{r['run']}_lidar_map.png"
        if os.path.exists(media_path(rel)):
            image(s, rel, (px + 22, 208, 446, 220))
        else:
            rrect(s, BG_DEEP, (px + 22, 208, 446, 220), 10)
            text(s, "no saved LiDAR grid for this run", (px + 245, 318), 14, FAINT, anchor="center")
        facts = [("confirmed", r["confirmed"]), ("candidates", r["candidates"]), ("sightings", r["sightings"]),
                 ("minutes", r["minutes"]), ("stuck", r["stuck"]),
                 ("floor m2", r.get("free_m2", "-")), ("back at start", fmt(r.get("back_at_start_m"), "{:.2f} m", "-"))]
        for j, (k, v) in enumerate(facts):
            cx = px + 22 + (j % 4) * 112
            cy = 440 + (j // 4) * 40
            text(s, str(v), (cx, cy), 17, TEXT, True)
            text(s, k, (cx, cy + 20), 11, FAINT)
        para(s, lesson, px + 22, 526, 446, 14, AMBER if r["run"] in (15, 22) else MUTED)
        text(s, "full_runs_summary.json · labels: the user, in the review window", (px + 22, 616), 11, FAINT)


# ============================================================ 11. run 22 on video
PHASES = [(0, "start", "connects, waits for the LiDAR map, loads the detector", GRAY),
          (9, "mission", "the search: frontiers, viewpoints and close checks", SKY),
          (351, "photo tour", "one close photo per piece, 1.0-1.9 m away", GREEN),
          (585, "review", "the user labels every piece; sends the dog back to two", VIOLET),
          (710, "return", "walks back to its start", AMBER)]
END_S = 741


class Run22VideoSlide(Slide):
    kicker, title = "The final run · on video", "Run 22, start to finish, through the dog's camera"
    hints = "Click the video: 4x MP4 (V)   ·   R: real-time MP4   ·   Y: YouTube   ·   Space pause   ·   → next slide"
    kicker_color = CORAL
    VIDEO = (60, 140, 760, 470)

    def enter(self):
        super().enter()
        self.vt, self.paused = 0.0, False

    def update(self, dt):
        super().update(dt)
        if not self.paused:
            self.vt += dt

    def key(self, k):
        if k == pygame.K_v:
            open_media(RUN22_4X)
        elif k == pygame.K_r:
            open_media(RUN22_RT)
        elif k == pygame.K_y:
            open_media(RUN22_YOUTUBE)
        elif k == pygame.K_SPACE:
            self.paused = not self.paused
        else:
            return False
        return True

    def click(self, pos, button):
        if inside(pos, self.VIDEO):
            open_media(RUN22_4X)
            return True
        x0, w = 60, 760
        if inside(pos, (x0, 620, w, 40)):            # click the timeline: jump the GIF there
            gif = Gif(RUN22_GIF)
            f = (pos[0] - x0) / w
            self.vt = f * gif.total
            return True
        return False

    def draw(self, s):
        D = self.app.context["data"]
        r = D["run22"]
        gif = Gif(RUN22_GIF)
        i = gif.index(self.vt)
        run_s = i / max(1, len(gif.frames) - 1) * END_S          # the GIF is one frame per ~4 s of the run
        video_card(s, self.VIDEO, gif.frames[i] if gif.frames else None,
                   "Run 22 · 40x speed in the slide", "click: the 4x MP4 · R: real time · Y: youtu.be/3Uly4_MtCnQ", self.t,
                   inside(mouse(), self.VIDEO))
        # phase timeline under the video
        x0, w, y = 60, 760, 626
        for j, (t0, name, _, col) in enumerate(PHASES):
            t1 = PHASES[j + 1][0] if j + 1 < len(PHASES) else END_S
            draw.rect(s, col, (x0 + w * t0 / END_S, y, max(2, w * (t1 - t0) / END_S - 2), 14), border_radius=4)
            if w * (t1 - t0) / END_S > 28:
                text(s, name, (x0 + w * t0 / END_S + 2, y + 18), 11, col)
        cx = x0 + w * run_s / END_S
        draw.line(s, TEXT, (cx, y - 6), (cx, y + 20), 2)
        cur = max(j for j, p in enumerate(PHASES) if p[0] <= run_s)
        # right: what is happening now + the funnel
        px = 850
        _, name, desc, col = PHASES[cur]
        rrect(s, CARD, (px, 140, 370, 130), 16)
        text(s, f"{int(run_s // 60)}:{int(run_s % 60):02d} in the run", (px + 20, 154), 14, FAINT, True)
        text(s, name.upper(), (px + 20, 178), 28, col, True)
        para(s, desc, px + 20, 218, 330, 15, TEXT)
        text(s, "FROM SIGHTINGS TO EVIDENCE", (px, 292), 12, FAINT, True)
        funnel = [(r.get("sightings"), "sightings of red things", SKY),
                  (r.get("candidates"), "candidates (one per object)", VIOLET),
                  (r.get("orange_rejected"), "rejected by the orange rule", CORAL),
                  (r.get("confirmed"), "confirmed after the photo tour", GREEN),
                  (r.get("confirmed_vinyl"), "of those, vinyl (user's label)", GREEN)]
        mx = max(v for v, _, _ in funnel if v) or 1
        for j, (v, lab, c) in enumerate(funnel):
            yy = 318 + j * 52
            frac = (v or 0) / mx
            ww = 370 * max(0.08, frac ** 0.45) * self.appear(0.1 * j)
            rrect(s, c, (px + (370 - ww) / 2, yy, ww, 30), 8, alpha=210)
            text(s, fmt(v, "{}"), (px + 185, yy + 15), 16, BG, True, anchor="center")
            text(s, lab, (px + 185, yy + 34), 11, MUTED, anchor="midtop")
        text(s, f"{fmt(r.get('minutes'), '{:.1f}')} min · {fmt(r.get('path_m'), '{:.1f}')} m walked · "
                f"{fmt(r.get('free_m2'), '{:.1f}')} m² mapped · back within {fmt(r.get('back_at_start_m'), '{:.2f}')} m",
             (px, 596), 13, TEXT)
        text(s, "full_runs_summary.json · run22_mission.log", (px, 622), 11, FAINT)


# ============================================================ 12. the photo tour
class PhotoTourSlide(Slide):
    kicker, title = "The final run · photo tour", "The close photo decides"
    hints = "Click a piece (or ↑ ↓) for its close photo and verdict   ·   S: the whole photo sheet   ·   → next"
    kicker_color = CORAL

    def enter(self):
        super().enter()
        self.sel, self.sheet = 0, False

    def key(self, k):
        n = len(self.app.context["data"]["run22_pieces"])
        if k == pygame.K_UP:
            self.sel = (self.sel - 1) % n
        elif k == pygame.K_DOWN:
            self.sel = (self.sel + 1) % n
        elif k == pygame.K_s:
            self.sheet = not self.sheet
        else:
            return False
        return True

    def click(self, pos, button):
        if self.sheet:
            self.sheet = False
            return True
        P = self.app.context["data"]["run22_pieces"]
        for i in range(len(P)):
            if inside(pos, self._row(i)):
                self.sel = i
                return True
        return False

    @staticmethod
    def _row(i):
        col, row = i // 7, i % 7
        return (60 + col * 300, 140 + row * 70, 290, 62)

    def draw(self, s):
        P = self.app.context["data"]["run22_pieces"]
        if self.sheet:
            rrect(s, BG_DEEP, (60, 130, 1160, 540), 14)
            image(s, f"{RUNS}/run22_photo_tour_sheet.jpg", (66, 136, 1148, 528))
            return
        for i, p in enumerate(P):
            x, y, w, h = self._row(i)
            on = i == self.sel
            ok = p["verdict"] == "confirmed"
            col = GREEN if (ok and p["vinyl"]) else (CORAL if ok != p["vinyl"] else GRAY)
            rrect(s, CARD2 if on else CARD, (x, y, w, h), 12, alpha=int(255 * self.appear(0.04 * i)))
            if on:
                draw.rect(s, col, (x, y, w, h), 2, border_radius=12)
            if p["photo"]:
                image(s, p["photo"], (x + 6, y + 6, 74, 50), "cover", 6)
            else:
                rrect(s, BG_DEEP, (x + 6, y + 6, 74, 50), 6)
                text(s, "no tour", (x + 43, y + 31), 11, FAINT, anchor="center")
            text(s, f"{p['id']}  ·  {p['surface']}", (x + 92, y + 8), 15, TEXT, True)
            text(s, p["verdict"], (x + 92, y + 32), 13, GREEN if ok else MUTED)
            mark(s, p["vinyl"], (x + w - 26, y + h / 2), 18, GREEN if p["vinyl"] else CORAL)
        p = P[self.sel]
        px = 680
        rrect(s, CARD, (px, 140, 540, 496), 16)
        if p["photo"]:
            image(s, p["photo"], (px + 16, 156, 508, 286))
        else:
            rrect(s, BG_DEEP, (px + 16, 156, 508, 286), 10)
            para(s, "No close photo: no reachable spot with a clear view. It kept its verdict from the search, "
                    "and the user labelled it from the search photos.", px + 40, 270, 460, 16, MUTED)
        ok = p["verdict"] == "confirmed"
        text(s, f"{p['id']} · {p['surface']} piece", (px + 20, 456), 20, TEXT, True)
        rows = [("verdict", p["verdict"], GREEN if ok else CORAL),
                ("close photo", p["tour"], TEXT),
                ("median hue", fmt(p["hue"], "{:.1f}") + "  (orange rule: above 4.5 rejected)", TEXT),
                ("user's label", "vinyl" if p["vinyl"] else "not vinyl", GREEN if p["vinyl"] else CORAL)]
        for j, (k, v, c) in enumerate(rows):
            yy = 490 + j * 28
            text(s, k, (px + 20, yy), 13, FAINT)
            text(s, v, (px + 140, yy), 15, c, True)
        text(s, "run22_verification.json · run22_photo_tour.json · run22_labels.json", (px + 20, 612), 11, FAINT)
        n_ok = sum(1 for q in P if q["verdict"] == "confirmed")
        n_ok_v = sum(1 for q in P if q["verdict"] == "confirmed" and q["vinyl"])
        n_rej_nv = sum(1 for q in P if q["verdict"] != "confirmed" and not q["vinyl"])
        n_rej = sum(1 for q in P if q["verdict"] != "confirmed")
        text(s, f"{n_ok_v} of {n_ok} confirmed were vinyl · {n_rej_nv} of {n_rej} rejected were not vinyl",
             (60, 640), 15, GREEN, True)
