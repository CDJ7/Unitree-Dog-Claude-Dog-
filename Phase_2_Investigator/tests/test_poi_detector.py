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
