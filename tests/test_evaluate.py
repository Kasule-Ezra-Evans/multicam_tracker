"""End-to-end check of evaluate.py against known synthetic ground truth."""
from multicam.selftest import generate_videos, write_ground_truth, stub_config, stub_components
from multicam.pipeline import Pipeline
from evaluate import evaluate


def test_evaluate_on_synthetic_truth(tmp_path):
    cameras = generate_videos(tmp_path / "videos")
    gt_dir = write_ground_truth(tmp_path / "gt", cameras)
    run_dir = tmp_path / "run"
    Pipeline(stub_config(warmup_frames=0), cameras, run_dir=run_dir, components=stub_components()).run()
    result = evaluate(run_dir, gt_dir)
    assert result["detection"]["precision"] > 0.9
    assert result["detection"]["recall"] > 0.9
    assert result["cross_camera"]["people"]["correct_link_rate"] == 1.0
    sweep = result["threshold_sweep_person"]
    assert len(sweep) >= 3 and all("f1" in row for row in sweep)
