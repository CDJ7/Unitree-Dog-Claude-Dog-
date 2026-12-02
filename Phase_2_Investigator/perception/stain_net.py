"""Stain segmentation network: a small U-Net that marks blood-like stain pixels in a 320x240 camera frame.

Trained on the GPU with simulator views and pixel-exact stain masks (scripts/build_stain_dataset.py,
training/train_stain_net.py). It replaces the colour rules of perception/poi_detector.py when a model is
given: colour alone mistook pink brick, wood and red furniture in the houses for stains.
Trained only on simulated images: on the real dog, check it against the colour detector before relying on it.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class StainUNet(nn.Module):
    def __init__(self, ch=(16, 32, 64, 128)):
        super().__init__()
        self.ch = ch
        self.downs = nn.ModuleList()
        cin = 3
        for c in ch:
            self.downs.append(_block(cin, c))
            cin = c
        self.mid = _block(ch[-1], ch[-1] * 2)
        self.ups = nn.ModuleList()
        self.upconvs = nn.ModuleList()
        cin = ch[-1] * 2
        for c in reversed(ch):
            self.upconvs.append(nn.ConvTranspose2d(cin, c, 2, stride=2))
            self.ups.append(_block(c * 2, c))
            cin = c
        self.head = nn.Conv2d(ch[0], 1, 1)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        """x: (B, 3, H, W) float in [0, 1], H and W divisible by 16. Returns logits (B, 1, H, W)."""
        x = (x - self.mean) / self.std
        skips = []
        for d in self.downs:
            x = d(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.mid(x)
        for up, block, s in zip(self.upconvs, self.ups, reversed(skips)):
            x = block(torch.cat([up(x), s], 1))
        return self.head(x)


class StainSegmenter:
    """Load a trained model and give per-pixel stain probabilities for RGB uint8 frames."""

    def __init__(self, path, device="cuda", threshold=None):
        st = torch.load(path, map_location=device, weights_only=False)
        self.net = StainUNet(tuple(st["ch"])).to(device).eval()
        self.net.load_state_dict(st["model"])
        self.device = device
        self.threshold = float(threshold if threshold is not None else st.get("threshold", 0.5))
        self.size = tuple(st.get("size", (240, 320)))

    @torch.no_grad()
    def prob(self, rgb):
        h, w = rgb.shape[:2]
        x = torch.from_numpy(np.ascontiguousarray(rgb)).to(self.device).permute(2, 0, 1)[None].float() / 255
        if (h, w) != self.size:
            x = F.interpolate(x, size=self.size, mode="bilinear", align_corners=False)
        with torch.autocast(device_type="cuda", enabled=self.device == "cuda"):
            p = torch.sigmoid(self.net(x)).float()
        if (h, w) != self.size:
            p = F.interpolate(p, size=(h, w), mode="bilinear", align_corners=False)
        return p[0, 0].cpu().numpy()

    def mask(self, rgb):
        return (self.prob(rgb) >= self.threshold).astype(np.uint8)
