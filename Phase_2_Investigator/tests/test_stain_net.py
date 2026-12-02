"""Stain U-Net plumbing: shapes, save / load round trip, frames of another size (the real camera's 480x270)."""
import numpy as np
import torch

from perception.stain_net import StainSegmenter, StainUNet


def test_unet_output_shape():
    net = StainUNet().eval()
    with torch.no_grad():
        assert net(torch.rand(2, 3, 240, 320)).shape == (2, 1, 240, 320)


def test_segmenter_round_trip_and_resizing(tmp_path):
    net = StainUNet()
    torch.save({"model": net.state_dict(), "ch": list(net.ch), "threshold": 0.7, "size": [240, 320]}, tmp_path / "m.pt")
    seg = StainSegmenter(tmp_path / "m.pt", device="cpu")
    assert seg.threshold == 0.7
    rgb = np.random.default_rng(0).integers(0, 255, (270, 480, 3), dtype=np.uint8)
    p = seg.prob(rgb)
    assert p.shape == (270, 480) and np.all((p >= 0) & (p <= 1))
    assert seg.mask(rgb).dtype == np.uint8
