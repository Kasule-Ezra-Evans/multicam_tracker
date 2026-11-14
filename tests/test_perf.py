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
    gallery = Gallery(0.6, 0.6)
    for _ in range(6):
        identity = gallery.seed(None, now=0.0)
        for _ in range(3):
            identity.add_anchor(l2_normalize(rng.randn(16)))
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
    assert resolve_model_name(registry, "auto", "detector") not in (None, "auto")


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
    from multicam.selftest import generate_videos, stub_config, stub_components
    from multicam.pipeline import Pipeline
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import evaluate as evaluate_module

    monkeypatch.setattr(gt, "GT_ROOT", tmp_path / "gt")
    cameras = generate_videos(tmp_path / "videos")
    config = stub_config(motion_gate=False, decode_strategy="frames")
    components = stub_components()
    run_dir = tmp_path / "run"
    Pipeline(config, cameras, run_dir=run_dir, components=components).run()
    info = gt.build(run_dir, "self", {}, 0.0, 1000.0)
    assert info["boxes"] > 0
    result = evaluate_module.evaluate(run_dir, tmp_path / "gt" / "self")
    assert result["alignment"]["evaluated_rows"] > 0
    assert result["detection"]["recall"] == 1.0 and result["detection"]["precision"] == 1.0
    assert result["cross_camera"]["people"]["false_link_rate"] in (0.0, None)


def test_investigation_index_case_review_and_clip(tmp_path):
    """Index a finished run, then: people, case, similar, review, clip export, clock times."""
    from multicam.selftest import generate_videos, stub_config, stub_components
    from multicam.pipeline import Pipeline
    from multicam.runindex import get_index
    from multicam.export import export_person_clip, clock_text
    from multicam.appearance import clothing_colors

    cameras = generate_videos(tmp_path / "videos")
    cameras[0]["recording_start"] = "2026-11-10T09:00:00"
    config = stub_config(motion_gate=False, decode_strategy="frames")
    components = stub_components()
    run_dir = tmp_path / "run"
    Pipeline(config, cameras, run_dir=run_dir, components=components).run()
    assert (run_dir / "index.sqlite").exists() and (run_dir / "embeddings.f32").exists()

    index = get_index(run_dir)
    listing = index.people(min_cameras=2)
    assert listing["total"] >= 1
    person = listing["people"][0]
    case = index.case(person["global_id"])
    assert case["segments"] and case["route"] and len(case["dwell_seconds"]) >= 2
    key = case["tracks"][0]["track_key"]
    is_person, vector = index.vector_for(key)
    top = index.similar(vector, is_person, limit=3)
    assert key in [r["track_key"] for r in top[:2]]  # itself at the top (ties with the same person)

    index.set_review(key, "rejected", person["global_id"])
    after = index.case(person["global_id"])
    assert any(t["track_key"] == key and t["review"] == "rejected" for t in after["tracks"])
    assert key not in index.membership()[0].get(person["global_id"], [])
    index.set_review(key, "clear", person["global_id"])
    assert key in index.membership()[0][person["global_id"]]

    clip = export_person_clip(index, person["global_id"], tmp_path / "clip.mp4", fps=4, padding=0.5,
                              width=320, height=180)
    assert clip["frames"] > 0 and (tmp_path / "clip.mp4").stat().st_size > 0 and len(clip["sha256"]) == 64
    assert clip["layout"] == "sequence"  # default: one camera at a time, full screen
    grid = export_person_clip(index, person["global_id"], tmp_path / "grid.mp4", fps=4, padding=0.5,
                              width=320, height=180, layout="grid")
    assert grid["frames"] > 0 and grid["layout"] == "grid"
    # overlapping cameras are replayed one after the other, so the sequence is never shorter
    assert clip["footage_shown_seconds"] >= grid["footage_shown_seconds"]

    assert clock_text({"offset": 0, "recording_start": "2026-11-10T09:00:00"}, 75) == "09:01:15"
    assert clock_text({"offset": 0}, 75).startswith("clip 1:15")
    red_top = np.zeros((200, 80, 3), np.uint8)
    red_top[30:100] = (0, 0, 200)
    red_top[110:180] = (120, 60, 10)
    assert clothing_colors(red_top) == ("red", "blue")


def test_time_windows_and_zone_geometry(tmp_path):
    import cv2
    from multicam.video import CameraReader
    from multicam.server.experimental import _points_inside
    path = tmp_path / "v.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for _ in range(200):
        writer.write(np.zeros((48, 64, 3), np.uint8))
    writer.release()
    reader = CameraReader("c", path, 5, time_windows=[[2.0, 4.0], [12.0, 13.0]])
    times = [round(item["timestamp"], 1) for item in reader]
    assert times and all(2.0 <= t <= 4.0 or 12.0 <= t <= 13.0 for t in times)
    assert any(t >= 12.0 for t in times)
    square = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    inside = _points_inside(np.array([[0.5, 0.5], [1.5, 0.5], [0.2, 0.9]]), square)
    assert inside.tolist() == [True, False, True]


def test_async_and_sync_reid_give_same_identities(tmp_path):
    """Background Re-ID must not change who is matched to whom on the self-test."""
    import csv
    from multicam.selftest import generate_videos, stub_config, stub_components
    from multicam.pipeline import Pipeline

    cameras = generate_videos(tmp_path / "videos")
    results = {}
    for mode in (False, True):
        config = stub_config(reid_async=mode, motion_gate=False)
        components = stub_components()
        run_dir = tmp_path / f"run_{mode}"
        Pipeline(config, [dict(c) for c in cameras], run_dir=run_dir, components=components).run()
        rows = list(csv.DictReader(open(run_dir / "identities.csv", encoding="utf-8")))
        # ByteTrack's local track numbers keep counting across runs in one
        # process, so tracks are compared by camera, class and time span.
        results[mode] = sorted((r["track_key"].split(":")[0], r["class"], r["first_time"],
                                r["last_time"], r["global_id"], r["matched_by"]) for r in rows)
    assert results[False] == results[True]


def test_clean_boxes_flags_overlaps_and_edges():
    from multicam.pipeline import Pipeline
    outputs = [{"box": [10, 10, 50, 120]}, {"box": [30, 12, 70, 125]}, {"box": [200, 10, 240, 120]},
               {"box": [0, 10, 40, 120]}, {"box": [300, 10, 340, 120]}, {"box": [336, 10, 376, 120]}]
    flags = Pipeline._clean_boxes(outputs, outputs, 640, 360)
    # two half-covered, one clean, one cut by the edge, two only touching (10% covered): clean
    assert flags == [False, False, True, False, True, True]


def test_selected_person_is_split_when_the_track_jumps_to_someone_else(tmp_path):
    """In-camera swap check: a selected track whose pictures stop matching is cut."""
    from multicam.selftest import generate_videos, stub_config, stub_components
    from multicam.pipeline import Pipeline

    cameras = generate_videos(tmp_path / "videos")
    pipeline = Pipeline(stub_config(), cameras[:1], run_dir=tmp_path / "run", components=stub_components(),
                        targets=[{"id": "t", "global_id": 1, "kind": "person", "camera_id": "cam1",
                                  "embedding": [0.0] * 32}])
    pipeline.logger = type("L", (), {"log_job": lambda self, row: None})()
    pipeline.active = {"cam1": {}}
    pipeline.camera_steps = {"cam1": 1}
    item = {"global_timestamp": 1.0, "frame_index": 10}
    track = pipeline._new_track_state("cam1", 5, {"box": [0, 0, 10, 30], "cls": 0}, item)
    track.update(global_id=1, finalized=True, embedding=np.eye(32, dtype=np.float32)[0], emit_live=True)
    pipeline.active["cam1"][5] = track
    pipeline.person_gallery.identities[1].anchors = [np.eye(32, dtype=np.float32)[0]]
    stranger = np.eye(32, dtype=np.float32)[1]
    for step in range(2):
        pipeline._apply_verify_job({"track": track, "embeddings": [stranger], "now": 2.0 + step})
    fresh = pipeline.active["cam1"][5]
    assert fresh is not track and fresh["track_key"] == "cam1:5.1" and fresh["global_id"] is None
    assert track["ended"] and pipeline.split_count == 1
    # The same person again does not split.
    same = pipeline._new_track_state("cam1", 6, {"box": [0, 0, 10, 30], "cls": 0}, item)
    same.update(global_id=1, finalized=True, embedding=np.eye(32, dtype=np.float32)[0])
    pipeline.active["cam1"][6] = same
    for step in range(3):
        pipeline._apply_verify_job({"track": same, "embeddings": [np.eye(32, dtype=np.float32)[0]], "now": 3.0})
    assert pipeline.active["cam1"][6] is same
