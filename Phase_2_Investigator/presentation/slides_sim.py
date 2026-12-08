"""
slides_sim.py - the simulated crime scene (Stage A), bloodstain analysis, the dog's own zone map
(Stage R) and the simulated stain search (Stage C).
"""

from engine import *  # noqa: F401,F403
from engine import Slide, bar, image, tabs
from data import fmt

SCENARIOS = [
    ("1", "Living room", "s1_living_room_blunt", "impact on the west wall, cast-off from the back-swing", "blunt (pipe)"),
    ("2", "Desk + bathroom", "s2_living_room_projected", "projected (arterial-style), drip trail through the door", "edged (knife)"),
    ("3", "Bedroom", "s3_bedroom_fall", "low impact on a nightstand, drip, hand smear", "none (fall)"),
    ("4", "Bedroom desk", "s4_bedroom_castoff", "small impact, two overhead cast-off swings onto the bed", "edged (knife)"),
    ("5", "Simple room", "s5_simple_room_bat", "impact on the south wall, drag smear, drip trail", "blunt (bat)"),
]


# ============================================================ 4. Stage A
class StageASlide(Slide):
    kicker, title = "Stage A · simulation", "A crime scene with real physics"
    hints = "1-5 or click a scenario   ·   M: the dog's exploration map   ·   → next slide"
    kicker_color = AMBER

    def enter(self):
        super().enter()
        self.sel, self.show_map, self.rects = 0, False, []

    def key(self, k):
        if pygame.K_1 <= k <= pygame.K_5:
            self.sel = k - pygame.K_1
        elif k == pygame.K_m:
            self.show_map = not self.show_map
        else:
            return False
        return True

    def click(self, pos, button):
        for i, r in enumerate(self.rects):
            if inside(pos, r):
                self.sel = i
                return True
        if inside(pos, (60, 190, 720, 470)):
            self.show_map = not self.show_map
            return True
        return False

    def draw(self, s):
        self.rects = tabs(s, 60, 140, [f"{n} {name}" for n, name, *_ in SCENARIOS], self.sel, AMBER, 14)
        n, name, sid, events, weapon = SCENARIOS[self.sel]
        rel = f"docs/media/a4_{sid}_map.jpg" if self.show_map else f"docs/media/a3_{sid}.jpg"
        rrect(s, BG_DEEP, (60, 190, 720, 470), 14)
        image(s, rel, (68, 198, 704, 454))
        text(s, "exploration + inspection map (M)" if self.show_map else "scene, spatter and ground truth (M: map)",
             (72, 640), 12, FAINT)
        x = 810
        rrect(s, CARD, (x, 190, 410, 470), 16)
        text(s, f"SCENARIO {n}", (x + 22, 208), 13, AMBER, True)
        text(s, name, (x + 22, 230), 26, TEXT, True)
        text(s, "EVENTS", (x + 22, 280), 11, FAINT, True)
        y = para(s, events, x + 22, 298, 366, 17, TEXT)
        text(s, "WEAPON CATEGORY", (x + 22, y + 14), 11, FAINT, True)
        text(s, weapon, (x + 22, y + 32), 17, TEXT)
        y += 80
        text(s, "HOW THE SPATTER IS MADE", (x + 22, y), 11, FAINT, True)
        for ln in ["Droplets flown with gravity + drag",
                   "Every flight step ray-cast onto the visible meshes",
                   "Stain shape W/L = sin α, tails and satellites",
                   "3 red distractors per scene that are not blood"]:
            y += 26
            circle(s, AMBER, (x + 28, y + 9), 3)
            text(s, ln, (x + 40, y), 14, MUTED)
        text(s, "docs/stage_a_checklist.md · docs/media/a3_*, a4_*", (x + 22, 630), 11, FAINT)


# ============================================================ 5. bloodstain analysis
class BPASlide(Slide):
    kicker, title = "Bloodstain-pattern analysis", "Reading the stains: angle, direction, origin, mechanism"
    hints = "G: angle error / origin error plot   ·   → next slide"
    kicker_color = AMBER

    def enter(self):
        super().enter()
        self.plot = 0

    def key(self, k):
        if k == pygame.K_g:
            self.plot = 1 - self.plot
            return True
        return False

    def click(self, pos, button):
        if inside(pos, (60, 140, 640, 520)):
            self.plot = 1 - self.plot
            return True
        return False

    def draw(self, s):
        B = self.app.context["data"]["bpa"]
        rrect(s, (245, 245, 245), (60, 140, 640, 480), 14)
        image(s, ["evaluation/results/angle_error.png", "evaluation/results/origin_error.png"][self.plot],
              (68, 148, 624, 464))
        text(s, ["impact-angle error per stain (G: origin error)", "area-of-origin error per event (G: angle error)"][self.plot],
             (68, 630), 13, FAINT)
        x = 730
        tiles = [(fmt(B["alpha_med"], "{:.1f}°"), f"median impact-angle error ({fmt(B['stains'], '{:,}')} stains)", AMBER),
                 (fmt(B["dir_med"], "{:.1f}°"), f"median direction error; {fmt(B['reversed'], '{:.1%}')} reversed", AMBER),
                 (fmt(B["origin_gravity"], "{:.2f} m"), f"area of origin, gravity-corrected ({B['events']} events)", GREEN),
                 (fmt(B["mech_test"], "{:.2f}"), "mechanism classifier, test accuracy", VIOLET)]
        for i, (v, lab, col) in enumerate(tiles):
            y = 140 + i * 82
            a = int(255 * self.appear(0.1 * i))
            rrect(s, CARD, (x, y, 490, 70), 14, alpha=a)
            text(s, v, (x + 20, y + 14), 32, col, True, alpha=a)
            text(s, lab, (x + 160, y + 26), 15, MUTED, alpha=a)
        # straight lines vs ballistic back-tracing
        y = 480
        text(s, "STRING METHOD vs GRAVITY-CORRECTED (median origin error)", (x, y), 12, FAINT, True)
        mx = max(B["origin_straight"] or 1, 0.01)
        for j, (lab, v, col) in enumerate([("straight lines", B["origin_straight"], CORAL),
                                           ("ballistic back-trace", B["origin_gravity"], GREEN)]):
            yy = y + 26 + j * 40
            text(s, lab, (x, yy), 14, TEXT)
            bar(s, x + 160, yy + 3, 260 * (self.appear(0.4)), 14, (v or 0) / mx, col)
            text(s, fmt(v, "{:.2f} m"), (x + 490, yy), 14, col, True, anchor="topright")
        text(s, "Ideal measurements of simulated stains (no camera): an upper bound for the robot.",
             (x, 610), 13, MUTED)
        text(s, "evaluation/results/bpa_eval.json · mechanism_classifier.json", (x, 632), 11, FAINT)


# ============================================================ 6. Stage R
class StageRSlide(Slide):
    kicker, title = "Stage R · the dog maps the room", "Its own LiDAR map, tagged with zones, no labels"
    hints = "G: go-to-zone result   ·   → next slide"
    kicker_color = SKY

    def enter(self):
        super().enter()
        self.goto = False

    def key(self, k):
        if k == pygame.K_g:
            self.goto = not self.goto
            return True
        return False

    def click(self, pos, button):
        if inside(pos, (60, 140, 620, 500)):
            self.goto = not self.goto
            return True
        return False

    def draw(self, s):
        R = self.app.context["data"]["stage_r"]
        rrect(s, (245, 245, 245), (60, 140, 620, 480), 14)
        image(s, "docs/media/stage_r/sim_goto_relocalised.png" if self.goto else "docs/media/stage_r/sim_r1854_zone_map.png",
              (68, 148, 604, 464))
        text(s, "go to two zones after relocalising (G)" if self.goto else
             "the dog's map of an unseen scene: zones in colour, path in blue (G: go-to-zone)", (68, 630), 13, FAINT)
        x = 710
        tiles = [(f"{R['goals_right']}/{R['goals_total']}", "zone goal points\nin the right zone", SKY),
                 (f"{R['goto_arrived']}/{R['goto_total']}", "go-to-zone\narrived", GREEN),
                 (f"{R['reloc_arrived']}/{R['reloc_total']}", "after a 40° / 2.5 m\nodometry offset", VIOLET),
                 (fmt(R["collisions"], "{}"), "collisions", TEAL)]
        for i, (v, lab, col) in enumerate(tiles):
            xx = x + i * 128
            a = int(255 * self.appear(0.1 * i))
            rrect(s, CARD, (xx, 140, 118, 110), 14, alpha=a)
            text(s, v, (xx + 14, 152), 30, col, True, alpha=a)
            for j, ln in enumerate(lab.split("\n")):
                text(s, ln, (xx + 14, 196 + j * 17), 12, MUTED, alpha=a)
        text(s, f"MAP CELLS IN THE RIGHT ZONE: {fmt(R['cell_acc'], '{:.3f}')} overall", (x, 276), 12, FAINT, True)
        for i, (z, acc) in enumerate((R["per_zone"] or {}).items()):
            y = 302 + i * 34
            text(s, z.replace("_", " "), (x, y), 15, TEXT)
            bar(s, x + 150, y + 3, 300 * self.appear(0.3), 14, acc or 0, SKY)
            text(s, fmt(acc, "{:.2f}"), (x + 510, y), 15, SKY, True, anchor="topright")
        para(s, "Why: in Test 2 the camera showed the zone the dog faced, not where it stood. Votes from every "
                "heading, on a LiDAR map, fix that. The bathroom was never entered (doorway narrower than the "
                "planning radius), so it has no votes.", x, 480, 510, 15, MUTED)
        text(s, f"relocalisation score {fmt(R['reloc_score'], '{:.2f}')} · docs/media/stage_r/*.json",
             (x, 632), 11, FAINT)


# ============================================================ 7. Stage C
class StageCSlide(Slide):
    kicker, title = "Stage C · simulated stain search", "Find it, keep off it, photograph it, analyse it"
    hints = "1 detector · 2 keep-out · 3 full missions   (or click the tabs)   ·   → next slide"
    kicker_color = VIOLET

    def enter(self):
        super().enter()
        self.tab, self.rects = 0, []

    def key(self, k):
        if pygame.K_1 <= k <= pygame.K_3:
            self.tab = k - pygame.K_1
            return True
        return False

    def click(self, pos, button):
        for i, r in enumerate(self.rects):
            if inside(pos, r):
                self.tab = i
                return True
        return False

    def draw(self, s):
        C = self.app.context["data"]["stage_c"]
        self.rects = tabs(s, 60, 140, ["1  Stain detector", "2  Keep-out", "3  Full missions S1-S5"], self.tab, VIOLET, 15)
        if self.tab == 0:
            rrect(s, BG_DEEP, (60, 190, 640, 450), 14)
            image(s, "docs/media/stage_c/detector_examples.jpg", (68, 198, 624, 434))
            x = 730
            text(s, "RED MASK -> REGIONS -> FEATURES -> RANDOM FOREST (CPU)", (x, 196), 12, FAINT, True)
            for j, (lab, d, col) in enumerate([("with depth (sim)", C["depth_test"], VIOLET),
                                               ("image only (real-dog case)", C["image_test"], SKY)]):
                y = 230 + j * 150
                text(s, lab, (x, y), 18, col, True)
                d = d or {}
                for i, (m, v) in enumerate([("precision", d.get("precision")), ("recall", d.get("recall")),
                                            ("distractors flagged", d.get("distractor_false_positive_rate"))]):
                    yy = y + 32 + i * 32
                    text(s, m, (x, yy), 14, MUTED)
                    bar(s, x + 160, yy + 3, 250 * self.appear(0.2), 13, v or 0, CORAL if i == 2 else col)
                    text(s, fmt(v, "{:.3f}"), (x + 490, yy), 14, TEXT, True, anchor="topright")
            para(s, "The scenes hide red towels, mugs, cushions and books in the same red as blood: the pattern and "
                    "the geometry separate them, not the colour.", x, 540, 490, 14, MUTED)
            text(s, "Test: the 5 hand-made scenarios · docs/media/stage_c/detector_metrics.json", (x, 622), 11, FAINT)
        elif self.tab == 1:
            for j, (rel, lab, v, col) in enumerate([
                    ("docs/media/stage_c/s1_evidence_map.png", "with keep-out", C["keepout"], GREEN),
                    ("docs/media/stage_c/s1_evidence_map_no_keepout.png", "without", C["no_keepout"], CORAL)]):
                x = 60 + j * 590
                rrect(s, (245, 245, 245), (x, 190, 570, 360), 14)
                image(s, rel, (x + 8, 198, 554, 344))
                stepped, after, total = v
                text(s, f"{lab}: {stepped}/{total} floor stains walked over", (x, 566), 20, col, True)
                text(s, f"{after} of them after the dog had already found them", (x, 596), 15, MUTED)
            text(s, "Scenario 1, same mission · confirmed floor evidence becomes a cost in the planner, not a wall · "
                    "s1_report_keepout.json, s1_report_no_keepout.json", (60, 630), 12, FAINT)
        else:
            cols = [("Scenario", 230), ("Clusters", 90), ("Stains in them", 120), ("Distractors", 100),
                    ("Walked over", 110), ("Close-ups", 90), ("Mechanism", 100), ("Origin error", 110)]
            x0, y = 60, 196
            x = x0
            for h, w in cols:
                text(s, h, (x, y), 13, FAINT, True)
                x += w
            for i, r in enumerate(C["missions"]):
                y = 226 + i * 50
                a = int(255 * self.appear(0.08 * i))
                rrect(s, CARD if i % 2 == 0 else BG, (x0 - 10, y - 8, 980, 44), 10, alpha=a)
                vals = [r.get("run", "").replace("_", " "), r.get("clusters_found"),
                        fmt(r.get("stains_in_found_clusters"), "{:.2f}"), r.get("distractors_flagged"),
                        r.get("floor_stains_stepped_on"), r.get("closeups"), r.get("mechanism_correct") or "-",
                        fmt(r.get("origin_error_median_m"), "{:.2f} m", "-")]
                x = x0
                for (h, w), v in zip(cols, vals):
                    col = GREEN if h == "Mechanism" and isinstance(v, str) and v[:1] == v[-1:] and v != "-" else TEXT
                    text(s, str(v) if v is not None else "-", (x, y + 4), 15, col, h == "Scenario")
                    x += w
            para(s, "After the search the dog takes close-ups of every confirmed cluster, measures every stain and "
                    "writes a scene report. A mechanism classifier retrained on simulated close-ups gets the "
                    "mechanism right wherever it could see the pattern; S4's cast-off is on a bed top, above the "
                    "camera.", 60, 530, 1160, 15, MUTED)
            text(s, "docs/media/stage_c/missions_simclose.json (S1-S3), s4_report.json, s5_report.json (n/a: not in those files)", (60, 630), 11, FAINT)
