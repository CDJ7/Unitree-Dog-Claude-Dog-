#!/usr/bin/env python3
"""Retrain the zone classifier for the new room, from scripts/record_zones.py recordings.

    python training/train_room_zones.py                      # check the data, train, test, install
    python training/train_room_zones.py --check              # only show the runs and the split
    python training/train_room_zones.py --epochs 1 --limit 200 --no-install   # quick smoke test

1. Checks datasets/room_zones/run_*: frames per area per run, and the split (Test 2's by_order rule:
   the last run is the test session, the second-to-last validation, the rest training). Every area
   should appear in every split.
2. Trains with Test 2's own code (Test2/q1_supervised/train.py, run unchanged with the config
   real_robot/room_zones.yaml): ImageNet ResNet18 fine-tuned, best validation macro-F1 kept.
3. Scores the held-out test session: accuracy, macro-F1, per-area recall/precision, confusion matrix ->
   outputs/room_zones/<model>/test_metrics.json (alongside best.pt, history.json, train_config.json).
4. Installs best.pt as perception/models/room_zones.pt (not in git). map_zones.py and real_check.py then
   use it instead of the old lab model.
Uses at most PHASE2_THREADS CPU threads (default 2); about 2 s per 100 training frames per epoch on 2 threads.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEST2 = ROOT.parent / "Test2"
CONFIG = ROOT / "real_robot" / "room_zones.yaml"
DATA = ROOT / "datasets" / "room_zones"
INSTALL = ROOT / "perception" / "models" / "room_zones.pt"


def runs_table(data, classes):
    import pandas as pd
    rows = []
    for meta_p in sorted(Path(data).glob("run_*/metadata.json")):
        d = pd.read_csv(meta_p.parent / "states.csv", usecols=["frame", "zone_id"])
        d = d[(d.frame >= 0) & (d.zone_id >= 0)]
        c = d.zone_id.value_counts()
        rows.append({"run": meta_p.parent.name, **{n: int(c.get(i, 0)) for i, n in enumerate(classes)},
                     "notes": json.loads(meta_p.read_text()).get("notes", "")})
    return rows


def check(data, classes, batch_size=32):
    rows = runs_table(data, classes)
    if len(rows) < 3:
        raise SystemExit(f"{len(rows)} run(s) in {data}: need at least 3 recording sessions (5 is better). "
                         "Record more with scripts/record_zones.py.")
    split = {r["run"]: "train" for r in rows[:-2]}
    split[rows[-2]["run"]], split[rows[-1]["run"]] = "val", "test"
    w = max(8, *(len(c) for c in classes))
    print(f"{'run':8s} {'split':6s} " + " ".join(f"{c:>{w}s}" for c in classes) + "  notes")
    for r in rows:
        print(f"{r['run']:8s} {split[r['run']]:6s} " + " ".join(f"{r[c]:>{w}d}" for c in classes) + f"  {r['notes']}")
    problems = []
    for s in ("train", "val", "test"):
        tot = {c: sum(r[c] for r in rows if split[r["run"]] == s) for c in classes}
        missing = [c for c, k in tot.items() if k == 0]
        if missing:
            problems.append(f"{s} has no frames of {', '.join(missing)}")
    for p in problems:
        print("WARN", p)
    n_train = sum(r[c] for r in rows if split[r["run"]] == "train" for c in classes)
    if n_train < 2 * batch_size:
        raise SystemExit(f"only {n_train} training frames (runs {', '.join(r['run'] for r in rows[:-2])}): record more; "
                         f"training needs at least {2 * batch_size} (a few hundred per area is the aim)")
    return rows, split, problems


def evaluate(out, cfg_path, data, model_name):
    """Score best.pt on the test session with Test 2's data pipeline (imported, not changed)."""
    import numpy as np
    import torch
    sys.path.insert(0, str(TEST2))
    from q1_supervised.data import ZoneDataset, build, load_cfg, normalize
    cfg = load_cfg(cfg_path)
    frames, split, cache, idx = build(cfg, data)
    ck = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
    names = list(ck["classes"])
    if model_name == "smallcnn":
        from q1_supervised.models import build_model
        m = build_model("smallcnn", len(names))
    else:
        import torchvision
        m = torchvision.models.resnet18(weights=None)
        m.fc = torch.nn.Linear(m.fc.in_features, len(names))
    m.load_state_dict(ck["state_dict"])
    m.eval()
    dl = torch.utils.data.DataLoader(ZoneDataset(cache, idx["test"]), batch_size=64, shuffle=False)
    ys, ps = [], []
    with torch.no_grad():
        for x, y in dl:
            ps.append(m(normalize(x)).argmax(1).numpy())
            ys.append(y.numpy())
    y, p = np.concatenate(ys), np.concatenate(ps)
    n = len(names)
    cm = np.zeros((n, n), int)
    np.add.at(cm, (y, p), 1)
    per = {}
    f1 = []
    for c in range(n):
        tp, fp, fn = cm[c, c], cm[:, c].sum() - cm[c, c], cm[c, :].sum() - cm[c, c]
        per[names[c]] = {"frames": int(cm[c].sum()), "recall": float(tp / max(1, tp + fn)),
                         "precision": float(tp / max(1, tp + fp))}
        f1.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    res = {"model": model_name, "test_runs": split["test"], "val_runs": split["val"], "train_runs": split["train"],
           "test_frames": int(len(y)), "accuracy": float((y == p).mean()), "macro_f1": float(np.mean(f1)),
           "majority_baseline": float(np.bincount(y, minlength=n).max() / max(1, len(y))),
           "per_area": per, "confusion": {"rows_true_cols_pred": names, "matrix": cm.tolist()},
           "best_epoch": int(ck.get("epoch", -1)), "best_val_macro_f1": float(ck.get("val_macro_f1", float("nan")))}
    (out / "test_metrics.json").write_text(json.dumps(res, indent=1))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--model", default="resnet18", choices=["resnet18", "smallcnn"])
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--limit", type=int, help="at most N training frames (smoke tests)")
    ap.add_argument("--out")
    ap.add_argument("--check", action="store_true", help="only show the runs and the split")
    ap.add_argument("--no-install", action="store_true", help="don't copy best.pt to perception/models/room_zones.pt")
    a = ap.parse_args()
    import yaml
    cfg_path, data = Path(a.config).resolve(), Path(a.data).resolve()
    cfg = yaml.safe_load(cfg_path.read_text())
    classes = cfg["classes"]
    _, _, problems = check(data, classes, cfg["train"]["batch_size"])
    if a.check:
        return
    out = Path(a.out or ROOT / "outputs" / "room_zones" / a.model).resolve()
    threads = os.environ.get("PHASE2_THREADS", "2")
    env = dict(os.environ, OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads)
    cmd = [sys.executable, str(TEST2 / "q1_supervised" / "train.py"), "--model", a.model, "--config", str(cfg_path),
           "--data", str(data), "--out", str(out)]
    if a.epochs:
        cmd += ["--epochs", str(a.epochs)]
    if a.limit:
        cmd += ["--limit", str(a.limit)]
    print("\n$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)
    os.environ.update(OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads)
    res = evaluate(out, cfg_path, data, a.model)
    print(f"\nTest session {', '.join(res['test_runs'])}: {res['test_frames']} frames, accuracy {res['accuracy']:.3f}, "
          f"macro-F1 {res['macro_f1']:.3f} (always guessing the biggest area: {res['majority_baseline']:.3f})")
    for c, v in res["per_area"].items():
        print(f"  {c:16s} {v['frames']:5d} frames   recall {v['recall']:.3f}   precision {v['precision']:.3f}")
    print(f"-> {out / 'test_metrics.json'}")
    if problems:
        print("WARN: some areas are missing from a split (above): the scores for those areas mean little.")
    if not a.no_install:
        INSTALL.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out / "best.pt", INSTALL)
        print(f"installed -> {INSTALL} (map_zones.py and real_check.py now use it)")


if __name__ == "__main__":
    main()
