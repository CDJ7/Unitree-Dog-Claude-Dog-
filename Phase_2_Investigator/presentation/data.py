"""
data.py - every number shown on the slides, read from the result files the project's scripts wrote.

Nothing here is typed in by hand except the narrative text on the slides; each value keeps the file
it came from (shown in small print on the slides). Paths are relative to Phase_2_Investigator/.
Missing files leave a value as None and the slide shows "n/a" instead of crashing.
"""

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PHASE2 = os.path.dirname(HERE)
RUNS = "docs/media/real_runs/20261205"


def _load(rel):
    try:
        with open(os.path.join(PHASE2, rel), encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"[slides] could not read {rel}: {e}")
        return None


def _get(d, *keys, default=None):
    for k in keys:
        if d is None:
            return default
        d = d.get(k) if isinstance(d, dict) else (d[k] if isinstance(d, list) and isinstance(k, int) and k < len(d) else None)
    return default if d is None else d


def load():
    D = {"files": {}}

    def src(key, rel):
        D["files"][key] = rel
        return _load(rel)

    # ---------------------------------------------------------------- Stage A + BPA
    bpa = src("bpa", "evaluation/results/bpa_eval.json")
    mech = src("mech", "evaluation/results/mechanism_classifier.json")
    D["bpa"] = {
        "stains": _get(bpa, "stains", "n"), "scenarios": _get(bpa, "scenarios"),
        "alpha_med": _get(bpa, "stains", "alpha_abs_err_median_deg"),
        "alpha_p90": _get(bpa, "stains", "alpha_abs_err_p90_deg"),
        "dir_med": _get(bpa, "stains", "gamma_abs_err_median_deg"),
        "reversed": _get(bpa, "stains", "direction_reversed_frac"),
        "events": _get(bpa, "origin", "events"),
        "origin_straight": _get(bpa, "origin", "straight_median_m"),
        "origin_gravity": _get(bpa, "origin", "gravity_median_m"),
        "origin_gravity_p90": _get(bpa, "origin", "gravity_p90_m"),
        "inside95": _get(bpa, "origin", "truth_inside_95pct_ellipsoid"),
        "mech_test": _get(mech, "accuracy", "test"),
    }
    # ---------------------------------------------------------------- Stage R
    mr = src("stage_r_map", "docs/media/stage_r/sim_r1854_map_report.json")
    g4 = src("stage_r_goto", "docs/media/stage_r/sim_goto_4zones.json")
    gr = src("stage_r_reloc", "docs/media/stage_r/sim_goto_relocalised.json")
    D["stage_r"] = {
        "time_s": _get(mr, "sim_time_s"), "path_m": _get(mr, "path_length_m"),
        "collisions": _get(mr, "n_collisions"),
        "cell_acc": _get(mr, "score", "cell_accuracy"),
        "per_zone": {k: v.get("accuracy") for k, v in (_get(mr, "score", "per_zone") or {}).items()},
        "goals_right": sum(1 for v in (_get(mr, "score", "goals") or {}).values() if v.get("correct")),
        "goals_total": len(_get(mr, "score", "goals") or {}),
        "look_arounds": _get(mr, "look_arounds"), "frames": _get(mr, "frames_tagged"),
        "goto_arrived": sum(1 for v in (_get(g4, "visits") or []) if v.get("arrived")),
        "goto_total": len(_get(g4, "visits") or []),
        "reloc_score": _get(gr, "relocalisation", "score"),
        "reloc_arrived": sum(1 for v in (_get(gr, "visits") or []) if v.get("arrived")),
        "reloc_total": len(_get(gr, "visits") or []),
    }
    # ---------------------------------------------------------------- Stage C
    det = src("detector", "docs/media/stage_c/detector_metrics.json")
    sc = src("simclose", "docs/media/stage_c/mechanism_simclose.json")
    ms = src("missions", "docs/media/stage_c/missions_simclose.json")
    ko = src("keepout", "docs/media/stage_c/s1_report_keepout.json")
    nko = src("no_keepout", "docs/media/stage_c/s1_report_no_keepout.json")
    missions = list(_get(ms, "runs") or [])
    done = {m.get("run") for m in missions}
    for key in ("s4_report", "s5_report"):                 # S4, S5 are in their own report files
        r = src(key, f"docs/media/stage_c/{key}.json")
        if not r or r.get("scenario") in done:
            continue
        sc_, an = r.get("score") or {}, r.get("analysis") or {}
        missions.append({"run": r.get("scenario"),
                         "clusters_found": f"{sc_.get('truth_found')}/{sc_.get('truth_clusters')}",
                         "distractors_flagged": f"{sc_.get('distractors_flagged')}/{sc_.get('distractors')}",
                         "floor_stains_stepped_on": f"{r.get('floor_stains_stepped_on')}/{r.get('floor_stains_total')}",
                         "mechanism_correct": an.get("mechanism_correct"),
                         "origin_error_median_m": an.get("origin_error_median_m")})
    D["stage_c"] = {
        "depth_test": _get(det, "depth", "test"), "image_test": _get(det, "image", "test"),
        "simclose_models": _get(sc, "models"),
        "missions": missions,
        "keepout": (_get(ko, "floor_stains_stepped_on"), _get(ko, "floor_stains_stepped_on_after_found"),
                    _get(ko, "floor_stains_total")),
        "no_keepout": (_get(nko, "floor_stains_stepped_on"), _get(nko, "floor_stains_stepped_on_after_found"),
                       _get(nko, "floor_stains_total")),
    }
    # ---------------------------------------------------------------- mission policy + buildings
    dp = src("policy", "docs/media/mission_policy/distill_v1_results.json")
    D["policy"] = {"held_out": _get(dp, "held_out") or {}, "iterations": _get(dp, "iterations") or []}
    bs = src("buildings", "docs/media/buildings/summary.json") or []
    D["buildings"] = {b.get("scenario"): b for b in bs} if isinstance(bs, list) else {}
    for key in ("s6_apartment_vinyl", "s7_office_vinyl", "s8_warehouse_vinyl"):
        D["buildings"].setdefault(key, {})
        D["buildings"][key]["video_run"] = src("video_" + key, f"docs/media/buildings/video_run_{key}_result.json")
    # ---------------------------------------------------------------- real dog
    runs = src("real_runs", f"{RUNS}/full_runs_summary.json") or []
    D["runs"] = runs
    for r in runs:
        lab = r.get("confirmed_vinyl")
        r["labels_known"] = lab is not None
    final = [r for r in runs if r.get("run", 0) >= 15 and r.get("labelled")]
    orange = [r for r in runs if r.get("run", 0) >= 17 and r.get("labelled")]
    D["real_totals"] = {
        "from15_confirmed": sum(r["confirmed"] for r in final),
        "from15_vinyl": sum(r.get("confirmed_vinyl", 0) for r in final),
        "from17_confirmed": sum(r["confirmed"] for r in orange),
        "from17_vinyl": sum(r.get("confirmed_vinyl", 0) for r in orange),
        "full_runs": len(runs),
    }
    r22 = next((r for r in runs if r.get("run") == 22), {})
    D["run22"] = r22
    D["run22_verification"] = src("run22_verification", f"{RUNS}/run22_verification.json")
    D["run22_tour"] = src("run22_tour", f"{RUNS}/run22_photo_tour.json")
    D["run22_labels"] = src("run22_labels", f"{RUNS}/run22_labels.json") or {}
    # one row per candidate the user labelled: verdict, close photo, hue, label
    cands = {c["id"]: c for c in (_get(D["run22_verification"], "candidates") or [])}
    shots = {s["id"]: s for s in (_get(D["run22_tour"], "shots") or [])}
    pieces = []
    for cid, lab in D["run22_labels"].items():
        c, s = cands.get(cid, {}), shots.get(cid, {})
        if s.get("skipped"):
            tour = "skipped (no clear view)"
        elif s.get("found"):
            tour = f"found, {s.get('offset_m', 0):.2f} m off"
        elif s:
            tour = "not found"
        else:
            tour = "-"
        photo = f"{RUNS}/run22_photos/{cid}.jpg"
        if not os.path.exists(os.path.join(PHASE2, photo)):
            photo = None
        pieces.append({"id": cid, "vinyl": bool(lab.get("vinyl")), "surface": lab.get("surface"),
                       "verdict": c.get("verdict", lab.get("verdict")), "tour": tour,
                       "found": s.get("found"), "skipped": bool(s.get("skipped")),
                       "distance": s.get("distance_m"), "hue": c.get("median_hue"),
                       "frames": c.get("frames_detected"), "viewpoints": c.get("viewpoints"),
                       "reason": c.get("reason", ""), "photo": photo, "xyz": lab.get("xyz")})
    pieces.sort(key=lambda p: (not (p["verdict"] == "confirmed"), not p["vinyl"], int(p["id"][1:])))
    D["run22_pieces"] = pieces
    return D


def fmt(v, f="{:.2f}", na="n/a"):
    try:
        return na if v is None else f.format(v)
    except Exception:
        return na


if __name__ == "__main__":
    D = load()
    print(json.dumps({k: v for k, v in D.items() if k not in ("runs", "run22_verification", "run22_tour",
                                                              "run22_labels", "buildings")}, indent=1,
                     default=str)[:4000])
