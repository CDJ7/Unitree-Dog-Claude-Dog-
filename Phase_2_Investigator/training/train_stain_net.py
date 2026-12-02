#!/usr/bin/env python3
"""Train the stain segmentation U-Net on the GPU (datasets/stains from scripts/build_stain_dataset.py).

    python training/train_stain_net.py --epochs 30 --out weights/stain_unet.pt

Scenes r200-r289 train, r290-r299 validate (split by scene, never by image). Weighted cross-entropy + Dice for
the extreme imbalance (stains are ~0.01% of pixels), mixed precision, masks dilated by 1 px (the segmentation
render misses some sub-pixel droplets the colour image still shows). The decision threshold is chosen on the
validation scenes for the best region-level F1 and saved with the model. Reports pixel and region scores:
a region (stain pixels merged within 6 px, as the detector does) counts as found if it overlaps the true mask.
"""
import argparse
import glob
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gpu import setup_gpu  # noqa: E402
from perception.stain_net import StainUNet  # noqa: E402


def load(scenes):
    rgb, mask = [], []
    k = np.ones((3, 3), np.uint8)
    for s in scenes:
        z = np.load(ROOT / f"datasets/stains/{s}.npz")
        rgb.append(z["rgb"])
        mask.append(np.array([cv2.dilate(m, k) for m in z["mask"]]))
    return np.concatenate(rgb), np.concatenate(mask)


def augment(x, y, gen):
    """x (B,3,H,W) float [0,1], y (B,1,H,W). Flips, brightness/contrast, tiny hue-preserving jitter, blur, noise."""
    B = x.shape[0]
    flip = torch.rand(B, device=x.device, generator=gen) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(-1), x)
    y = torch.where(flip[:, None, None, None], y.flip(-1), y)
    b = (torch.rand(B, 1, 1, 1, device=x.device, generator=gen) - 0.5) * 0.3
    c = 1 + (torch.rand(B, 1, 1, 1, device=x.device, generator=gen) - 0.5) * 0.4
    x = (x - 0.5) * c + 0.5 + b
    blur = torch.rand(B, device=x.device, generator=gen) < 0.3
    if blur.any():
        k = torch.tensor([1.0, 2.0, 1.0], device=x.device)
        k = (k[:, None] * k[None]) / 16
        xb = F.conv2d(x[blur].reshape(-1, 1, *x.shape[2:]), k[None, None], padding=1).reshape(-1, 3, *x.shape[2:])
        x = x.clone()
        x[blur] = xb
    x = x + torch.randn(x.shape, device=x.device, generator=gen) * 0.02
    return x.clamp(0, 1), y


def regions(mask, merge_px=6):
    k = np.ones((2 * merge_px + 1,) * 2, np.uint8)
    n, lab = cv2.connectedComponents(cv2.dilate(mask, k))
    return n - 1, lab


def region_scores(pred, true, merge_px=6, min_px=4):
    """Precision / recall of regions: predicted regions overlapping a true stain; true regions hit by a prediction."""
    tp_p = n_p = tp_t = n_t = 0
    for p, t in zip(pred, true):
        npr, lp = regions(p, merge_px)
        for i in range(1, npr + 1):
            r = (lp == i) & (p > 0)
            if r.sum() < min_px:
                continue
            n_p += 1
            tp_p += int((t[r] > 0).any())
        ntr, lt = regions(t, merge_px)
        for i in range(1, ntr + 1):
            r = (lt == i) & (t > 0)
            n_t += 1
            tp_t += int((p[r] > 0).any())
    prec = tp_p / n_p if n_p else 1.0
    rec = tp_t / n_t if n_t else 1.0
    return prec, rec, 2 * prec * rec / max(prec + rec, 1e-9), n_p, n_t


@torch.no_grad()
def predict(net, rgb, device, bs=64):
    out = []
    for i in range(0, len(rgb), bs):
        x = torch.from_numpy(rgb[i:i + bs]).to(device).permute(0, 3, 1, 2).float() / 255
        with torch.autocast(device_type="cuda", enabled=device == "cuda"):
            out.append(torch.sigmoid(net(x)).float().cpu().numpy()[:, 0])
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--pos-weight", type=float, default=20.0)
    ap.add_argument("--out", type=Path, default=ROOT / "weights/stain_unet.pt")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    device = setup_gpu(seed=a.seed)
    files = sorted(Path(p).stem for p in glob.glob(str(ROOT / "datasets/stains/r*.npz")))
    train = [s for s in files if int(s[1:]) < 290]
    val = [s for s in files if 290 <= int(s[1:]) < 300]
    assert not any(int(s[1:]) >= 300 for s in files), "test scenes found in the dataset folder"
    xtr, ytr = load(train)
    xva, yva = load(val)
    print(f"train {len(xtr)} views ({len(train)} scenes), val {len(xva)} views ({len(val)} scenes), "
          f"stain pixels {ytr.mean():.4%}", flush=True)
    net = StainUNet().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * int(np.ceil(len(xtr) / a.batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    gen = torch.Generator(device=device).manual_seed(a.seed)
    X = torch.from_numpy(xtr).to(device)                       # whole set on the GPU (uint8: ~1.2 GB)
    Y = torch.from_numpy(ytr).to(device)
    pw = torch.tensor(a.pos_weight, device=device)
    best, t0 = None, time.time()
    for ep in range(a.epochs):
        net.train()
        perm = torch.randperm(len(X), device=device, generator=gen)
        tot = 0.0
        for i in range(0, len(X), a.batch):
            idx = perm[i:i + a.batch]
            x = X[idx].permute(0, 3, 1, 2).float() / 255
            y = Y[idx][:, None].float()
            x, y = augment(x, y, gen)
            with torch.autocast(device_type="cuda", enabled=device == "cuda"):
                logit = net(x)
                bce = F.binary_cross_entropy_with_logits(logit.float(), y, pos_weight=pw)
                p = torch.sigmoid(logit.float())
                dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
                loss = bce + dice
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += float(loss) * len(idx)
        net.eval()
        pv = predict(net, xva, device)
        prec, rec, f1, n_p, n_t = region_scores((pv >= 0.5).astype(np.uint8), yva)
        print(f"epoch {ep + 1:2d}  loss {tot / len(X):.4f}  val regions @0.5: precision {prec:.2f} recall {rec:.2f} "
              f"F1 {f1:.2f} ({n_p} predicted, {n_t} true)  ({time.time() - t0:.0f} s)", flush=True)
        if best is None or f1 > best[0]:
            best = (f1, {k: v.detach().cpu() for k, v in net.state_dict().items()}, ep + 1)
    net.load_state_dict(best[1])
    pv = predict(net, xva, device)
    scores = {}
    for thr in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        scores[thr] = region_scores((pv >= thr).astype(np.uint8), yva)
    thr = max(scores, key=lambda t: scores[t][2])
    pix = (pv >= thr)
    tp = float((pix & (yva > 0)).sum())
    pix_prec, pix_rec = tp / max(pix.sum(), 1), tp / max((yva > 0).sum(), 1)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": best[1], "ch": list(net.ch), "threshold": thr, "size": [240, 320], "epoch": best[2],
                "val": {"threshold": thr, "region_precision": scores[thr][0], "region_recall": scores[thr][1],
                        "region_f1": scores[thr][2], "pixel_precision": pix_prec, "pixel_recall": pix_rec,
                        "train_scenes": train, "val_scenes": val}}, a.out)
    summary = {"best_epoch": best[2], "threshold": thr,
               "val_by_threshold": {str(k): [round(v, 3) for v in s[:3]] for k, s in scores.items()},
               "pixel_precision": round(pix_prec, 3), "pixel_recall": round(pix_rec, 3)}
    (a.out.with_suffix(".json")).write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
