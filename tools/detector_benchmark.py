#!/usr/bin/env python3
"""Which person detector should the app use? Measure, don't guess.

There is no hand-labelled ground truth yet, so the biggest, slowest detector
(YOLO11x at 1280 px) acts as a stand-in "teacher": its confident person boxes
are treated as the answer key. Every candidate (smaller model / picture size)
is scored against it on the SAME frames sampled from your own cameras:

  recall     share of the teacher's people the candidate also found
  precision  share of the candidate's boxes that the teacher agrees with
  F1         2PR / (P + R): one number that is high only if BOTH are high
  small_recall  recall on far-away people (box shorter than 80 px)
  recognisable_recall  recall on people tall enough to re-identify (>= 100 px):
             the people the app can actually follow across cameras
  ms         time per frame on this laptop (median, after warm-up)

Caveat (say this when presenting): the teacher makes mistakes too, so these
are agreement scores, not true accuracy. Step 2 (your own answer key) replaces
the teacher with real labels.

Usage:
  python tools/detector_benchmark.py --frames 120 --out comparisons/detectors.json
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from multicam.detectors import build_detector  # noqa: E402
from multicam.registry import load_registry, get_model  # noqa: E402
from multicam.video import frame_at, probe_video  # noqa: E402

CANDIDATES = [("yolo11n", 640), ("yolo11s", 640), ("yolo11s", 960), ("yolo11s_int8", 960),
              ("yolo11s", 1280), ("yolo11m", 640), ("yolo11m", 800), ("yolo11m", 960), ("yolo11l", 640)]
RECOGNISABLE = 100  # px: people at least this tall can be re-identified
TEACHER = ("yolo11x", 1280)


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(pred, ref, threshold=0.5):
    """Greedy one-to-one matching by IoU; returns (true positives, matched ref indexes)."""
    pairs = sorted(((iou(p, r), i, j) for i, p in enumerate(pred) for j, r in enumerate(ref)),
                   reverse=True)
    used_p, used_r = set(), set()
    for value, i, j in pairs:
        if value < threshold:
            break
        if i in used_p or j in used_r:
            continue
        used_p.add(i)
        used_r.add(j)
    return len(used_p), used_r


def sample_frames(cameras, count):
    """Evenly spaced frames across every camera's recording."""
    per_camera = max(1, count // max(1, len(cameras)))
    frames = []
    for camera in cameras:
        duration = float(probe_video(camera["path"])["duration_seconds"])
        for k in range(per_camera):
            t = duration * (k + 0.5) / per_camera
            frame, _, _ = frame_at(camera["path"], t)
            if frame is not None:
                frames.append((camera["name"], round(t, 1), frame))
    return frames


def run_detector(name, imgsz, frames, device, conf):
    entry = get_model(load_registry(), name, model_type="detector")
    detector = build_detector(entry, {"classes": [0], "imgsz": imgsz, "conf": conf, "device": device,
                                      "rect_inference": True})
    for _, _, frame in frames[:3]:
        detector.detect(frame)  # warm-up (compilation, caches)
    boxes, times = [], []
    for _, _, frame in frames:
        start = time.perf_counter()
        detections = detector.detect(frame)
        times.append((time.perf_counter() - start) * 1000.0)
        boxes.append([d["box"] for d in detections])
    return boxes, statistics.median(times), getattr(detector, "device", device)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workspace", default=str(ROOT / "data" / "workspace.json"))
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--device", default="gpu")
    parser.add_argument("--out", default=str(ROOT / "comparisons" / "detectors.json"))
    args = parser.parse_args()

    cameras = json.loads(Path(args.workspace).read_text(encoding="utf-8"))["cameras"]
    print(f"Sampling {args.frames} frames from {len(cameras)} cameras...", flush=True)
    frames = sample_frames(cameras, args.frames)

    cache = Path(args.out).with_suffix(".teacher.json")
    key = [[name, t] for name, t, _ in frames]
    cached = json.loads(cache.read_text()) if cache.exists() else {}
    if cached.get("frames") == key:
        teacher, teacher_ms = cached["boxes"], cached["ms"]
        print("Teacher boxes loaded from cache", flush=True)
    else:
        print(f"Teacher {TEACHER[0]} @ {TEACHER[1]} px...", flush=True)
        teacher, teacher_ms, teacher_device = run_detector(*TEACHER, frames, args.device, conf=0.45)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps({"frames": key, "boxes": teacher, "ms": teacher_ms}))
    total_people = sum(len(b) for b in teacher)
    print(f"  {total_people} people in {len(frames)} frames, {teacher_ms:.0f} ms/frame")

    results = []
    for name, imgsz in CANDIDATES:
        boxes, ms, device = run_detector(name, imgsz, frames, args.device, conf=0.3)
        tp = fp = fn = small_total = small_found = big_total = big_found = 0
        for pred, ref in zip(boxes, teacher):
            hits, matched = match(pred, ref)
            tp += hits
            fp += len(pred) - hits
            fn += len(ref) - hits
            for j, r in enumerate(ref):
                if r[3] - r[1] < 80:
                    small_total += 1
                    small_found += j in matched
                if r[3] - r[1] >= RECOGNISABLE:
                    big_total += 1
                    big_found += j in matched
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        f1 = 2 * precision * recall / max(1e-9, precision + recall)
        row = {"model": name, "imgsz": imgsz, "precision": round(precision, 3), "recall": round(recall, 3),
               "f1": round(f1, 3), "small_recall": round(small_found / max(1, small_total), 3),
               "recognisable_recall": round(big_found / max(1, big_total), 3),
               "ms_per_frame": round(ms, 1), "device": device}
        results.append(row)
        print(f"  {name:8s} {imgsz:5d}px  P {precision:.3f}  R {recall:.3f}  F1 {f1:.3f}  "
              f"small R {row['small_recall']:.3f}  recognisable R {row['recognisable_recall']:.3f}  {ms:6.1f} ms",
              flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"teacher": {"model": TEACHER[0], "imgsz": TEACHER[1], "people": total_people,
                                           "ms_per_frame": round(teacher_ms, 1)},
                               "frames": len(frames), "candidates": results}, indent=2), encoding="utf-8")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
