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
