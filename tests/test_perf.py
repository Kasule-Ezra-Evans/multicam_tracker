"""Tests for the laptop-performance changes (shapes, batching, gating, auto names)."""
import numpy as np

from multicam.onnx_backend import rect_shape, letterbox
from multicam.matching import Gallery, l2_normalize
from multicam.video import MotionGate
from multicam.registry import load_registry
from multicam.pipeline import resolve_model_name, resolve_camera_workers
from multicam.reid import StubReID, embed_tracks
from multicam.accel import normalize_device


def test_rect_shape_for_16_9():
    assert rect_shape(1080, 1920, 480) == (288, 480)
    assert rect_shape(1080, 1920, 640) == (384, 640)
    padded, scale, _ = letterbox(np.zeros((1080, 1920, 3), np.uint8), rect_shape(1080, 1920, 480))
    assert padded.shape[:2] == (288, 480) and abs(scale - 0.25) < 1e-6


def test_vectorized_gallery_matches_reference():
    rng = np.random.RandomState(0)
    gallery = Gallery(0.6, 0.05, 3, 1800)
    for _ in range(6):
        identity = gallery.seed(None, now=0.0)
        for _ in range(3):
            identity.add_embedding(l2_normalize(rng.randn(16)), 3)
    query = l2_normalize(rng.randn(16))
    reference = sorted((ident.distance_to(query), gid) for gid, ident in gallery.identities.items())
    scored = gallery.candidates(query, "camA")
    assert [g for _, g, _ in scored] == [g for _, g in reference]
    assert np.allclose([d for d, _, _ in scored], [d for d, _ in reference], atol=1e-5)
    assert abs(scored[0][2] - (reference[1][0] - reference[0][0])) < 1e-5


def test_embed_tracks_one_call_per_group():
    reid = StubReID(dim=8)
    crops = [np.full((20, 10, 3), v, np.uint8) for v in (10, 200)]
    out = embed_tracks(reid, [[crops[0]], [crops[1], crops[1]], []])
    assert out[2] is None
    assert np.allclose(out[0], reid.embed_track([crops[0]]))
    assert np.allclose(out[1], reid.embed_track([crops[1]]))


def test_motion_gate_quiet_vs_moving():
    gate = MotionGate()
    still = np.full((288, 480, 3), 90, np.uint8)
    assert gate.score(still) == 1.0          # first frame always analysed
    assert not gate.active(gate.score(still))
    moving = still.copy()
    moving[100:250, 200:280] = 250
    assert gate.active(gate.score(moving))


def test_auto_model_names_resolve():
    registry = load_registry()
    assert resolve_model_name(registry, "auto", "tracker") == "bytetrack"
    assert resolve_model_name(registry, "auto", "plate_detector") not in (None, "auto")
    assert resolve_model_name(registry, "paddleocr", "ocr") == "paddleocr"


def test_device_and_worker_budget():
    assert normalize_device("cuda") == "auto"
    assert normalize_device("GPU") == "gpu"
    assert resolve_camera_workers(0, 7, 7, accelerated=True) == 2
    assert 1 <= resolve_camera_workers(0, 7, 7) <= 6
    assert resolve_camera_workers(3, 7, 7) == 3


def test_placement_balances_and_respects_missing_npu(monkeypatch):
    import multicam.placement as placement
    table = {"det": {"GPU": 7.0, "NPU": 6.6, "CPU": 40.0},
             "reid": {"GPU": 17.0, "NPU": 20.0, "CPU": 50.0},
             "plate": {"GPU": 85.0, "NPU": 21.0, "CPU": 200.0}}
    monkeypatch.setattr(placement, "timings_for",
                        lambda path, shape, devices, progress=None: {d: table[path][d] for d in devices})
    models = {"detector": {"path": "det", "shape": [1], "calls_per_second": 35},
              "person_reid": {"path": "reid", "shape": [8], "calls_per_second": 2},
              "plate_detector": {"path": "plate", "shape": [1], "calls_per_second": 1}}
    # Laptop with iGPU + NPU: the two accelerators share the work.
    monkeypatch.setattr(placement, "accelerators", lambda: ["GPU", "NPU"])
    result = placement.plan(models)
    devices = result["devices"]
    assert set(devices.values()) == {"GPU", "NPU"}       # both accelerators share the work
    assert "CPU" not in devices.values()                  # CPU kept for tracking/decoding
    assert max(result["busy"].values()) < 0.25            # no device overloaded
    # Laptop without an NPU: nothing is ever placed on it.
    monkeypatch.setattr(placement, "accelerators", lambda: ["GPU"])
    devices = placement.plan(models)["devices"]
    assert "NPU" not in devices.values() and devices["detector"] == "GPU"
    # A device whose compile failed (None) is never chosen.
    table["det"]["GPU"] = None
    assert placement.plan(models)["devices"]["detector"] == "CPU"
    # No accelerators at all: everything on the CPU.
    monkeypatch.setattr(placement, "accelerators", lambda: [])
    assert set(placement.plan(models)["devices"].values()) == {"CPU"}


def test_keyframe_strategy_on_generated_video(tmp_path):
    import cv2
    import pytest
    from multicam.video import CameraReader, pyav_available
    if not pyav_available():
        pytest.skip("PyAV not installed")
    path = tmp_path / "v.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 96))
    for i in range(100):
        frame = np.zeros((96, 160, 3), np.uint8)
        frame[:, (i * 3) % 160] = 255
        writer.write(frame)
    writer.release()
    reader = CameraReader("c", path, 0.5)
    if reader.keyframe_interval is None:
        pytest.skip("encoder wrote too few keyframes")
    assert reader.strategy == "keyframes"
    items = list(reader)
    assert items and all(b["timestamp"] > a["timestamp"] for a, b in zip(items, items[1:]))
    exact = CameraReader("c", path, 5, decode_strategy="frames")
    assert exact.strategy == "frames" and len(list(exact)) >= 45


def test_ground_truth_from_reference_run_scores_itself_perfectly(tmp_path, monkeypatch):
    """A run scored against ground truth built from itself must be perfect."""
    import sys
    from pathlib import Path
    import multicam.groundtruth as gt
    from multicam.selftest import generate_videos, ColorStubDetector, StubPlateDetector, StubOCR, \
        _marker_resolver
    from multicam.pipeline import Pipeline
    from multicam.trackers import ByteTrack
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import evaluate as evaluate_module

    monkeypatch.setattr(gt, "GT_ROOT", tmp_path / "gt")
    cameras = generate_videos(tmp_path / "videos")
    config = {"mode": "benchmark", "threads": 1, "process_fps": 10, "warmup_frames": 2,
              "classes": [0, 2], "track_buffer_seconds": 1.0, "min_track_frames": 3,
              "match_threshold": 0.4, "vehicle_match_threshold": 0.3, "crop_selection": "sharpness_size",
              "plate_conf_threshold": 0.5, "preprocessing": {"scope": "crop"}, "motion_gate": False,
              "decode_strategy": "frames"}
    components = {"detector": ColorStubDetector(), "tracker_factory": lambda: ByteTrack(track_buffer=10),
                  "person_reid": StubReID(dim=32), "vehicle_reid": StubReID(dim=32),
                  "plate_detector": StubPlateDetector(), "ocr": StubOCR(resolver=_marker_resolver)}
    run_dir = tmp_path / "run"
    Pipeline(config, cameras, run_dir=run_dir, components=components).run()
    info = gt.build(run_dir, "self", {}, 0.0, 1000.0)
    assert info["boxes"] > 0
    result = evaluate_module.evaluate(run_dir, tmp_path / "gt" / "self")
    assert result["alignment"]["evaluated_rows"] > 0
    assert result["detection"]["recall"] == 1.0 and result["detection"]["precision"] == 1.0
    assert result["cross_camera"]["people"]["false_link_rate"] in (0.0, None)


def test_async_and_sync_reid_give_same_identities(tmp_path):
    """Background Re-ID must not change who is matched to whom on the self-test."""
    import csv
    from multicam.selftest import generate_videos, ColorStubDetector, StubPlateDetector, StubOCR, \
        _marker_resolver
    from multicam.pipeline import Pipeline
    from multicam.trackers import ByteTrack

    cameras = generate_videos(tmp_path / "videos")
    results = {}
    for mode in (False, True):
        config = {"mode": "benchmark", "threads": 1, "process_fps": 10, "warmup_frames": 2,
                  "classes": [0, 2], "track_buffer_seconds": 1.0, "car_linking": "plate_then_appearance",
                  "min_track_frames": 3, "match_threshold": 0.4, "vehicle_match_threshold": 0.3,
                  "crop_selection": "sharpness_size", "plate_conf_threshold": 0.5,
                  "preprocessing": {"scope": "crop"}, "reid_async": mode, "motion_gate": False}
        components = {"detector": ColorStubDetector(), "tracker_factory": lambda: ByteTrack(track_buffer=10),
                      "person_reid": StubReID(dim=32), "vehicle_reid": StubReID(dim=32),
                      "plate_detector": StubPlateDetector(), "ocr": StubOCR(resolver=_marker_resolver)}
        run_dir = tmp_path / f"run_{mode}"
        Pipeline(config, [dict(c) for c in cameras], run_dir=run_dir, components=components).run()
        rows = list(csv.DictReader(open(run_dir / "identities.csv", encoding="utf-8")))
        # ByteTrack's local track numbers keep counting across runs in one
        # process, so tracks are compared by camera, class and time span.
        results[mode] = sorted((r["track_key"].split(":")[0], r["class"], r["first_time"],
                                r["last_time"], r["global_id"], r["matched_by"]) for r in rows)
    assert results[False] == results[True]
