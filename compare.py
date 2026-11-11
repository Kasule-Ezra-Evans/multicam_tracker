#!/usr/bin/env python3
"""Run several configurations on the same videos and compare accuracy vs cost.

Usage:
  python compare.py config/experiments/reid_baselines.yaml
  python compare.py config/experiments/detector_comparison.yaml --dry-run

Runs execute one at a time in benchmark mode so they do not compete for CPU.
Outputs land in comparisons/<name>/: results.csv, summary.md and charts.
"""

import argparse
import csv
import itertools
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from multicam.config import load_config, load_yaml, PROJECT_ROOT as ROOT  # noqa: E402
from multicam.registry import load_registry, get_model, refresh_status  # noqa: E402
from multicam.video import probe_video  # noqa: E402

COMPARISONS_DIR = ROOT / "comparisons"


def expand_configs(experiment):
    """Return the list of (label, config-override) runs, including repeats."""
    base = experiment.get("base", {})
    vary = experiment.get("vary", {}) or {}
    repeats = int(experiment.get("repeats", 1))
    keys = sorted(vary)
    combos = list(itertools.product(*[vary[k] for k in keys])) if keys else [()]
    runs = []
    for combo in combos:
        override = dict(base)
        label_parts = []
        for key, value in zip(keys, combo):
            override[key] = value
            label_parts.append(f"{key}={value}")
        label = ",".join(label_parts) or "base"
        for repeat in range(repeats):
            runs.append((label, repeat, override))
    return runs


def weight_status_note(config):
    """Flag runs whose Re-ID weights are not Re-ID-trained."""
    registry = load_registry()
    notes = []
    for key, domain in (("reid", "person"), ("vehicle_reid", "vehicle")):
        name = config.get(key)
        if not name or name in ("auto", "none"):
            continue
        entry = get_model(registry, name, "reid", domain)
        if entry:
            status = refresh_status(entry)
            if status in ("needs_training", "bootstrap_synthetic"):
                notes.append(f"{name}: weights not Re-ID-trained ({status})")
    return "; ".join(notes)


def run_comparison(experiment, cameras, progress=None, cancel_event=None):
    """Execute every configuration and write results.csv, summary.md, charts."""
    from multicam.pipeline import Pipeline
    name = experiment.get("name", "comparison")
    out_dir = COMPARISONS_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = expand_configs(experiment)
    total = len(runs)
    if progress:
        progress(0, total)
    rows = []
    for index, (label, repeat, override) in enumerate(runs):
        if cancel_event is not None and cancel_event.is_set():
            break
        config = load_config(overrides=override)
        config["mode"] = "benchmark"
        run_dir = out_dir / f"run_{index:03d}_{label.replace('=', '_').replace(',', '_')}_r{repeat}"
        try:
            pipeline = Pipeline(config, cameras, run_dir=run_dir)
            summary = pipeline.run()
        except Exception as error:
            rows.append({"label": label, "repeat": repeat, "throughput_fps": "",
                         "latency_mean_ms": "", "latency_p95_ms": "", "cpu_time_s": "",
                         "peak_ram_mb": "", "real_time_factor": "", "global_ids": "",
                         "weights_note": f"RUN FAILED: {error}",
                         **{k: v for k, v in override.items()}})
            if progress:
                progress(index + 1, total)
            continue
        row = {"label": label, "repeat": repeat,
               "throughput_fps": summary["throughput_fps"],
               "timeline_speed": summary.get("timeline_speed"),
               "wall_clock_s": summary.get("wall_clock_seconds"),
               "detector_device": summary.get("detector_device"),
               "placement": json.dumps(summary.get("placement") or {}),
               "sampling": ";".join(f"{c}:{v.get('strategy')}@{v.get('effective_fps')}"
                                    for c, v in (summary.get("decode") or {}).items()),
               "latency_mean_ms": summary["latency_ms"]["mean"],
               "latency_p95_ms": summary["latency_ms"]["p95"],
               "cpu_time_s": summary["process_cpu_time_seconds"],
               "peak_ram_mb": summary["peak_ram_mb"],
               "real_time_factor": summary["real_time_factor"],
               "global_ids": summary["global_ids"],
               "weights_note": weight_status_note(config)}
        row.update({k: v for k, v in override.items() if k in
                    ("detector", "tracker", "reid", "vehicle_reid", "process_fps", "imgsz",
                     "car_linking", "crop_selection", "ocr", "plate_detector", "device",
                     "decode_strategy", "person_id_timing", "motion_gate")})
        if experiment.get("ground_truth"):
            row.update(_accuracy(run_dir, experiment["ground_truth"]))
        rows.append(row)
        if progress:
            progress(index + 1, total)
    _write_outputs(out_dir, rows, experiment)
    return {"name": name, "runs": len(rows), "total": total, "out_dir": str(out_dir)}


def _accuracy(run_dir, ground_truth):
    """Accuracy columns for one run against a ground-truth set (see groundtruth.py)."""
    from multicam.groundtruth import GT_ROOT, safe_name
    import evaluate as evaluate_module
    gt_dir = GT_ROOT / safe_name(ground_truth)
    try:
        result = evaluate_module.evaluate(run_dir, gt_dir)
    except Exception as error:
        return {"accuracy_note": f"evaluation failed: {error}"}
    (Path(run_dir) / "evaluation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    people = result.get("cross_camera", {}).get("people", {})
    detection = result.get("detection", {})
    return {"idf1": result.get("cross_camera", {}).get("idf1_all"),
            "detection_precision": detection.get("precision"),
            "detection_recall": detection.get("recall"),
            "person_correct_link_rate": people.get("correct_link_rate"),
            "person_false_link_rate": people.get("false_link_rate")}


def _write_outputs(out_dir, rows, experiment):
    """Write results.csv, summary.md (mean/std over repeats) and bar charts."""
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with open(out_dir / "results.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    import numpy as np
    labels = sorted({r["label"] for r in rows})
    metrics = ["throughput_fps", "timeline_speed", "latency_mean_ms", "cpu_time_s", "peak_ram_mb"]
    if experiment.get("ground_truth"):
        metrics += ["idf1", "detection_recall", "detection_precision", "person_false_link_rate"]
    lines = [f"# Comparison: {experiment.get('name', '')}", "",
             "| config | " + " | ".join(f"{m} (mean +/- std)" for m in metrics) + " | weights |",
             "|---|" + "---|" * (len(metrics) + 1)]
    aggregated = {}
    for label in labels:
        subset = [r for r in rows if r["label"] == label]
        cells = []
        aggregated[label] = {}
        for metric in metrics:
            values = [float(r[metric]) for r in subset if r.get(metric) not in (None, "")]
            mean = float(np.mean(values)) if values else 0.0
            std = float(np.std(values)) if values else 0.0
            aggregated[label][metric] = mean
            cells.append(f"{mean:.2f} +/- {std:.2f}")
        note = subset[0].get("weights_note", "")
        lines.append(f"| {label} | " + " | ".join(cells) + f" | {note or 'ready'} |")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for metric in metrics:
            figure, axis = plt.subplots(figsize=(8, 4))
            axis.bar(labels, [aggregated[l][metric] for l in labels])
            axis.set_title(metric)
            axis.tick_params(axis="x", rotation=45)
            figure.tight_layout()
            figure.savefig(out_dir / f"chart_{metric}.png", dpi=100)
            plt.close(figure)
    except Exception:
        pass  # charts are optional; tables are the source of truth


def main():
    """CLI entry: load an experiment YAML and run it."""
    parser = argparse.ArgumentParser(description="Compare configurations on the same videos.")
    parser.add_argument("experiment", help="path to an experiment YAML")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--cameras", default=None, help="override cameras YAML")
    args = parser.parse_args()
    experiment = load_yaml(args.experiment)
    runs = expand_configs(experiment)
    print(f"Total runs: {len(runs)}")
    if args.dry_run:
        for label, repeat, override in runs:
            print(f"  {label} repeat={repeat} {override}")
        return
    cameras_path = args.cameras or experiment.get("cameras", str(ROOT / "config" / "cameras.yaml"))
    data = load_yaml(cameras_path)
    cameras = []
    for camera in data.get("cameras", []):
        path = Path(camera["path"])
        if not path.is_absolute():
            path = ROOT / path
        camera = dict(camera)
        camera["path"] = str(path)
        camera["info"] = probe_video(path)
        cameras.append(camera)
    if not cameras:
        print("No cameras found. Upload videos in the web app or set config/cameras.yaml.")
        raise SystemExit(1)
    result = run_comparison(experiment, cameras, progress=lambda d, t: print(f"  {d}/{t}"))
    print(f"\nComparison complete: {result['out_dir']}")


if __name__ == "__main__":
    main()