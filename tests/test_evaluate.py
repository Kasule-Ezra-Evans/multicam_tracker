"""End-to-end check of evaluate.py against known synthetic ground truth."""
from pathlib import Path

from multicam.selftest import (generate_videos, write_ground_truth, ColorStubDetector,
                               StubReID, StubPlateDetector, StubOCR, _marker_resolver, FPS)
from multicam.trackers import ByteTrack
from multicam.pipeline import Pipeline
from evaluate import evaluate


def test_evaluate_on_synthetic_truth(tmp_path):
    cameras = generate_videos(tmp_path / "videos")
    gt_dir = write_ground_truth(tmp_path / "gt", cameras)
    run_dir = tmp_path / "run"
    config = {
        "mode": "benchmark", "process_fps": FPS, "warmup_frames": 0, "conf": 0.25,
        "classes": [0, 2], "detector": "stub", "tracker": "bytetrack",
        "track_buffer_seconds": 1.0, "reid": "stub", "vehicle_reid": "stub",
        "car_linking": "plate_then_appearance", "min_track_frames": 3,
        "match_threshold": 0.4, "vehicle_match_threshold": 0.3,
        "crop_selection": "sharpness_size", "plate_detector": "stub", "ocr": "stub",
        "preprocessing": {"scope": "crop"},
    }
    components = {
        "detector": ColorStubDetector(),
        "tracker_factory": lambda: ByteTrack(track_buffer=10),
        "person_reid": StubReID(dim=32), "vehicle_reid": StubReID(dim=32),
        "plate_detector": StubPlateDetector(), "ocr": StubOCR(resolver=_marker_resolver),
    }
    Pipeline(config, cameras, run_dir=run_dir, components=components).run()
    result = evaluate(run_dir, gt_dir)
    assert result["detection"]["precision"] > 0.9
    assert result["detection"]["recall"] > 0.9
    assert result["cross_camera"]["people"]["correct_link_rate"] == 1.0
    assert result["cross_camera"]["cars"]["correct_link_rate"] == 1.0
    assert result["plates"]["exact_match_accuracy"] is not None
    assert len(result["threshold_sweep_person"]) >= 3