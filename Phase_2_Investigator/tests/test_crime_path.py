"""POI map merging and the crime-path reconstruction rules, on small hand-made scenes."""
import json
import glob
from pathlib import Path

import numpy as np
import pytest

from analysis.crime_path import CrimePathConfig, reconstruct
from analysis.poi_map import POIMap, dist_xy

ROOT = Path(__file__).resolve().parents[1]


def wall_spatter(m, x, size=100.0, normal=(0, 1, 0), z=1.2):
    m.add("stain", "stain", (x, 0.0, z), "wall", normal, size=size)


CFG1 = CrimePathConfig(min_obs=1)   # hand-made stains are added once: count them as confirmed


def test_merge_same_surface_only():
    m = POIMap()
    m.add("stain", "stain", (1.0, 1.0, 0.0), "floor", size=5)
    m.add("stain", "stain", (1.1, 1.0, 0.0), "floor", size=9)       # same stain seen again
    m.add("stain", "stain", (1.1, 1.0, 0.0), "wall", (1, 0, 0))     # different surface: separate
    m.add("object", "knife", (3.0, 3.0, 0.0))
    m.add("object", "knife", (3.2, 3.0, 0.0))
    m.add("object", "shoe", (3.2, 3.0, 0.0))
    assert len(m.stains("floor")) == 1 and m.stains("floor")[0].n_obs == 2 and m.stains("floor")[0].size == 9
    assert len(m.stains("wall")) == 1
    assert sorted(p.label for p in m.objects()) == ["knife", "shoe"]


def test_save_load_round_trip(tmp_path):
    m = POIMap()
    m.add("stain", "stain", (1.0, 2.0, 1.1), "wall", (0, 1, 0), size=12)
    m.add("object", "bat", (2.0, 2.0, 0.1), conf=0.7)
    m.save(tmp_path / "p.json")
    m2 = POIMap.load(tmp_path / "p.json")
    assert [p.to_dict() for p in m2.pois] == [p.to_dict() for p in m.pois]


def test_no_stains_nothing_to_reconstruct():
    rec = reconstruct(POIMap(), CFG1)
    assert rec.attack is None and "No blood-like stains" in rec.summary()[0]


def test_attack_in_front_of_heaviest_wall_spatter():
    m = POIMap()
    wall_spatter(m, 2.0, size=300)
    m.add("stain", "stain", (5.0, 3.0, 1.0), "wall", (-1, 0, 0), size=20)       # minor spatter elsewhere
    rec = reconstruct(m, CFG1)
    assert rec.attack.xy == pytest.approx((2.0, CrimePathConfig().attack_standoff_m))
    assert rec.attack.confidence == pytest.approx(300 / 320)


def test_fallout_ignored_and_final_near_attack():
    m = POIMap()
    wall_spatter(m, 2.0)
    m.add("stain", "stain", (2.1, 0.1, 0.0), "floor", size=50)        # fallen spatter at the wall's foot
    m.add("stain", "stain", (2.6, 1.2, 0.0), "floor", size=10)        # pool where the victim lay
    rec = reconstruct(m, CFG1)
    assert rec.evidence["fallout"] and rec.finals[0].name == "collapsed near the attack"
    assert rec.finals[0].xy == pytest.approx((2.6, 1.2))


def test_trail_gives_second_hypothesis_and_weapon():
    m = POIMap()
    wall_spatter(m, 2.0)
    for i in range(1, 5):                                              # drips every metre, leading away
        m.add("stain", "stain", (2.0 + i, 0.5 + 0.2 * i, 0.0), "floor", size=3)
    m.add("object", "baseball bat", (6.2, 1.4, 0.05))
    rec = reconstruct(m, CFG1)
    assert [h.name for h in rec.finals] == ["collapsed near the attack", "moved along the trail"]
    assert rec.finals[1].xy == pytest.approx((6.0, 1.3))
    assert len(rec.trail) == 4
    assert rec.weapons and rec.weapons[0][1] == "baseball bat"


def test_gap_breaks_the_trail():
    m = POIMap()
    wall_spatter(m, 2.0)
    m.add("stain", "stain", (6.0, 3.0, 0.0), "floor", size=3)          # far, isolated: not a trail
    rec = reconstruct(m, CFG1)
    assert rec.trail == [] and len(rec.finals) == 1


def test_no_raised_spatter_uses_floor_concentration():
    m = POIMap()
    m.add("stain", "stain", (1.0, 1.0, 0.0), "floor", size=40)
    m.add("stain", "stain", (1.2, 1.1, 0.0), "floor", size=30)
    rec = reconstruct(m, CFG1)
    assert dist_xy(rec.attack.xy, (1.1, 1.05)) < 0.1


@pytest.mark.parametrize("f", sorted(glob.glob(str(ROOT / "sim_env/build/scenarios/s*/ground_truth.json"))))
def test_ground_truth_scenarios_within_1_5_m(f):
    """With perfect detection (ground-truth clusters) the attack spot is within 0.6 m and the best final
    hypothesis within 1.5 m on the five hand-made scenarios (regression guard; random scenes are the real test)."""
    gt = json.load(open(f))
    v = [m for m in gt["mannequins"] if m.get("role") == "victim"]
    if not v:
        pytest.skip("no victim: a red-vinyl scenario (6-8), nothing to reconstruct")
    v = v[0]
    rec = reconstruct(POIMap.from_ground_truth(gt))
    assert dist_xy(rec.attack.xy, v.get("event_position") or v["position"]) < 0.6
    assert min(dist_xy(h.xy, v["position"]) for h in rec.finals) < 1.5


def test_stains_seen_too_rarely_are_ignored():
    m = POIMap()
    for _ in range(5):
        wall_spatter(m, 2.0, size=50)                                   # real spatter, confirmed 5x
    m.add("stain", "stain", (6.0, 4.0, 0.6), "wall", (0, -1, 0), size=900)  # red object in shadow, seen once
    rec = reconstruct(m, CrimePathConfig(min_obs=3))
    assert rec.attack.xy == pytest.approx((2.0, CrimePathConfig().attack_standoff_m))


def floor_trail(m, x0=1.0, x1=4.0, y=1.0, n=7):
    for x in np.linspace(x0, x1, n):
        m.add("stain", "stain", (x, y, 0.0), "floor", size=3)


def test_floor_only_trail_end_nearer_wall_is_attack():
    m = POIMap()
    floor_trail(m)
    walls = np.column_stack((np.zeros(50), np.linspace(-1, 3, 50)))           # wall along x = 0
    rec = reconstruct(m, CFG1, walls)
    assert rec.attack.xy == pytest.approx((1.0, 1.0))
    assert rec.finals[0].name == "slumped against the nearest wall"
    assert rec.finals[0].xy[0] == pytest.approx(CFG1.sit_off_wall_m, abs=0.05)
    assert rec.finals[1].xy == pytest.approx((4.0, 1.0))
    assert rec.trail[0] == pytest.approx((1.0, 1.0)) and rec.trail[-1] == pytest.approx((4.0, 1.0))


def test_floor_only_without_walls_reports_both_ends_with_low_confidence():
    m = POIMap()
    floor_trail(m)
    rec = reconstruct(m, CFG1)
    ends = {tuple(round(v, 2) for v in rec.attack.xy), tuple(round(v, 2) for v in rec.finals[-1].xy)}
    assert ends == {(1.0, 1.0), (4.0, 1.0)}
    assert rec.attack.confidence < 0.5 and "can't be told" in rec.attack.why
