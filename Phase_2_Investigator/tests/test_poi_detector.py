"""Stain detector (colour) on synthetic 320x240 images: each case is one that fooled an earlier version in sim."""
import cv2
import numpy as np
import pytest

from perception.poi_detector import POIDetector, POIDetectorConfig


@pytest.fixture(scope="module")
def det():
    return POIDetector(POIDetectorConfig(use_objects=False, stain_model=None))   # the colour rules


def image(bg_rgb):
    return np.full((240, 320, 3), bg_rgb, np.uint8)


def hsv_rgb(h, s, v):
    return tuple(int(x) for x in cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2RGB)[0, 0])


CREAM = hsv_rgb(23, 27, 239)          # simple-room wall (measured)


def test_spatter_dots_on_plain_wall_found(det):
    img = image(CREAM)
    rng = np.random.default_rng(0)
    for x, y in rng.integers([60, 40], [140, 120], size=(40, 2)):      # faint single-pixel droplets (measured)
        img[y, x] = hsv_rgb(8, 61, 203)
    blobs, _ = det.stains(img)
    assert len(blobs) >= 1 and sum(b.area_px for b in blobs) >= 30


def test_single_stray_pixel_ignored(det):
    img = image(CREAM)
    img[100, 100] = hsv_rgb(8, 120, 150)
    assert det.stains(img)[0] == []


def test_vivid_red_object_with_shaded_side_ignored(det):
    img = image(CREAM)
    img[80:140, 100:160] = hsv_rgb(179, 235, 191)                   # red cushion (measured)
    img[80:140, 160:175] = hsv_rgb(179, 200, 90)                    # its shaded side: dull red
    assert det.stains(img)[0] == []


def test_pink_tinted_wall_is_not_a_stain(det):
    img = image(hsv_rgb(8, 45, 225))                                 # pale pink brick, the whole frame
    rng = np.random.default_rng(1)
    noise = rng.integers(-6, 7, size=img.shape[:2])
    img[..., 1] = np.clip(img[..., 1].astype(int) + noise, 0, 255).astype(np.uint8)
    assert det.stains(img)[0] == []


def test_dark_stain_on_pink_wall_still_found(det):
    img = image(hsv_rgb(8, 45, 225))
    cv2.circle(img, (160, 120), 6, hsv_rgb(2, 150, 90), -1)          # dark-red stain on the pink wall
    blobs, _ = det.stains(img)
    assert len(blobs) == 1 and blobs[0].area_px >= 50


GREY_FLOOR = hsv_rgb(20, 10, 160)
FLOOR_VINYL = hsv_rgb(0, 80, 150)     # floor vinyl at ~2 m on the real dog: glare-washed (S ~45-100)


@pytest.fixture(scope="module")
def real_det():
    """The real dog's red-vinyl settings (real/real_go2.yaml: bg_px 41, merge_px 12, min_dot_px 16, ...)."""
    from pathlib import Path

    import yaml

    from real.investigation import detector_kw
    cfg = yaml.safe_load(open(Path(__file__).resolve().parents[1] / "real/real_go2.yaml"))
    return POIDetector(POIDetectorConfig(use_objects=False, **detector_kw(cfg)))


def two_pieces(img, colour):
    img[100:114, 100:114] = colour                # a square piece
    img[118:124, 104:112] = colour                # a smaller one 4 px below it (within merge_px)
    return img


def test_two_pieces_side_by_side_are_recorded_as_parts(real_det):
    """Real dog 2026-12-05 (C14): two floor pieces a few px apart merged into one region that filled its outline
    badly (0.25-0.49), so the pair scored similarity 0 and was rejected."""
    blobs, _ = real_det.stains(two_pieces(image(GREY_FLOOR), FLOOR_VINYL))
    assert len(blobs) == 1 and blobs[0].parts is not None
    assert sorted(p.area_px for p in blobs[0].parts) == [48, 196]
    assert all(len(p.pix[0]) == p.area_px for p in blobs[0].parts)


def test_piece_cut_by_a_glare_stripe_stays_one_piece(real_det):
    img = image(GREY_FLOOR)
    img[100:116, 100:116] = FLOOR_VINYL
    img[107:109, 100:116] = GREY_FLOOR            # a glare stripe across it
    blobs, _ = real_det.stains(img)
    assert len(blobs) == 1 and blobs[0].area_px == 16 * 14 and blobs[0].parts is None


def flat_frame(rgb, position, rotation):
    """A camera 1 m from a flat surface, looking straight at it."""
    from sim_env.interfaces import CameraFrame, intrinsics_from_fovy, pose_matrix
    H, W = rgb.shape[:2]
    return CameraFrame(0.0, rgb, np.full((H, W), 1.0, np.float32), intrinsics_from_fovy(W, H, 60.0),
                       pose_matrix(np.array(position, float), np.array(rotation, float)))


def test_pieces_side_by_side_are_split_on_the_floor_only(real_det):
    down = np.column_stack([[1, 0, 0], [0, -1, 0], [0, 0, -1]])          # looking down from 1 m: the floor
    stains, _ = real_det.detect_frame(flat_frame(two_pieces(image(GREY_FLOOR), FLOOR_VINYL), (0, 0, 1.0), down))
    assert [b.surface for b in stains] == ["floor", "floor"]
    assert all(b.fill > 0.9 for b in stains)
    ahead = np.column_stack([[0, -1, 0], [0, 0, -1], [1, 0, 0]])         # looking at a wall 1 m ahead
    wall_vinyl = hsv_rgb(0, 160, 140)                                     # face-on wall vinyl (S ~150)
    stains, _ = real_det.detect_frame(flat_frame(two_pieces(image(GREY_FLOOR), wall_vinyl), (0, 0, 0.3), ahead))
    assert [b.surface for b in stains] == ["wall"] and stains[0].area_px == 196 + 48
