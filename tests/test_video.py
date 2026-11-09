"""Tests for timestamp-based frame skipping and frame extraction."""
import cv2
import numpy as np
import pytest

from multicam.video import CameraReader, frame_at, probe_video


@pytest.fixture
def tiny_video(tmp_path):
    path = tmp_path / "tiny.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 64))
    for i in range(60):  # 2 seconds at 30 fps
        writer.write(np.full((64, 64, 3), i % 255, dtype=np.uint8))
    writer.release()
    return path


def test_probe(tiny_video):
    info = probe_video(tiny_video)
    assert info["fps"] == pytest.approx(30, abs=0.1)
    assert info["duration_seconds"] == pytest.approx(2.0, abs=0.1)


def test_timestamp_skipping(tiny_video):
    reader = CameraReader("cam", tiny_video, process_fps=10)
    items = list(reader)
    times = [item["timestamp"] for item in items]
    # Processed frames land on ~0.1s boundaries regardless of the 30fps source.
    assert len(items) == pytest.approx(20, abs=2)
    gaps = [b - a for a, b in zip(times, times[1:])]
    assert all(abs(g - 0.1) < 0.05 for g in gaps)
    # Skipped frames are counted (30fps source, 10fps processed -> ~2 skipped each).
    assert sum(item["skipped"] for item in items) > 0


def test_process_fps_changes_spacing(tiny_video):
    slow = list(CameraReader("cam", tiny_video, process_fps=5))
    fast = list(CameraReader("cam", tiny_video, process_fps=10))
    assert len(fast) > len(slow)


def test_frame_at(tiny_video):
    frame, seconds, index = frame_at(tiny_video, 1.0)
    assert frame is not None
    assert seconds == pytest.approx(1.0, abs=0.05)
    assert index == 30