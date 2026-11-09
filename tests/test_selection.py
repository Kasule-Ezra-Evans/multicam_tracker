"""Tests for crop scoring and the best-crop keeper."""
import cv2
import numpy as np
import pytest

from multicam.selection import CropKeeper, sharpness_score, size_score, crop_box


def sharp_image():
    rng = np.random.RandomState(0)
    return (rng.rand(120, 60, 3) * 255).astype(np.uint8)


def test_sharpness_decreases_with_blur():
    image = sharp_image()
    sharp = sharpness_score(image)
    blurred = sharpness_score(cv2.GaussianBlur(image, (9, 9), 3))
    more = sharpness_score(cv2.GaussianBlur(image, (17, 17), 6))
    assert sharp > blurred > more


def test_size_score():
    assert size_score(np.zeros((100, 50, 3), np.uint8)) == pytest.approx(np.sqrt(5000))


def test_first_crop_always_kept():
    keeper = CropKeeper("sharpness_size", top_k=2)
    first = np.zeros((40, 20, 3), np.uint8)  # low score (blank)
    better = sharp_image()
    assert keeper.offer(first, 0, 0.0, [0, 0, 20, 40])
    keeper.offer(better, 1, 0.1, [0, 0, 60, 120])
    kept = keeper.best()
    assert any(np.array_equal(c["crop"], first) for c in kept), "first crop must survive"


def test_top_k_replacement():
    keeper = CropKeeper("sharpness_size", top_k=2)
    keeper.offer(np.zeros((10, 10, 3), np.uint8), 0, 0.0, [0, 0, 10, 10])
    keeper.offer(np.zeros((12, 12, 3), np.uint8), 1, 0.1, [0, 0, 12, 12])
    keeper.offer(sharp_image(), 2, 0.2, [0, 0, 60, 120])
    assert len(keeper.crops) == 2
    # The sharp large crop replaced the worst (smallest) one.
    assert keeper.best()[0]["frame_index"] == 2


def test_first_strategy_keeps_only_first():
    keeper = CropKeeper("first", top_k=3)
    keeper.offer(sharp_image(), 0, 0.0, [0, 0, 60, 120])
    assert not keeper.offer(sharp_image(), 1, 0.1, [0, 0, 60, 120])
    assert len(keeper.crops) == 1


def test_all_strategy_keeps_every():
    keeper = CropKeeper("all", top_k=1)
    for i in range(4):
        keeper.offer(sharp_image(), i, i * 0.1, [0, 0, 60, 120])
    assert len(keeper.crops) == 4


def test_crop_box_clips():
    frame = np.zeros((100, 100, 3), np.uint8)
    crop = crop_box(frame, [-10, -10, 50, 50])
    assert crop.shape[0] <= 100 and crop.shape[1] <= 100
    assert crop.size > 0