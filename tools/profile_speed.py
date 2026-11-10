#!/usr/bin/env python3
"""Measure where analysis time actually goes, so slowness can be fixed with evidence.

Benchmarks each pipeline stage in isolation on a 1080p frame/video:
decode (read vs grab-skip), detection at several input sizes, person Re-ID,
plate OCR, the Hungarian match itself, and replay frame access (open+seek per
request vs a persistent sequential decoder). Prints a table and a verdict.

Usage:
  python tools/profile_speed.py [--video path.mp4] [--seconds 2]
"""

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from multicam.video import frame_at  # noqa: E402
from multicam.detectors import YoloOnnxDetector  # noqa: E402
from multicam.reid import OsnetOnnxReID  # noqa: E402
from multicam.ocr import RapidOcrEngine  # noqa: E402
from multicam.matching import Gallery  # noqa: E402
from multicam.registry import load_registry, get_model, weights_path  # noqa: E402


def timeit(fn, repeats=5):
    """Median milliseconds over repeats (first call discarded as warm-up)."""
    fn()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000)
    return float(np.median(samples))


def make_1080p_video(path, seconds=2, fps=30):
    """Create a short 1920x1080 clip if no real one is supplied."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1920, 1080))
    base = np.zeros((1080, 1920, 3), np.uint8)
    base[:] = (60, 90, 120)
    for i in range(seconds * fps):
        frame = base.copy()
        cv2.rectangle(frame, (200 + i * 8, 300), (400 + i * 8, 800), (200, 180, 160), -1)
        writer.write(frame)
    writer.release()
    return path


def main():
    parser = argparse.ArgumentParser(description="Profile pipeline stage costs.")
    parser.add_argument("--video", default=None)
    parser.add_argument("--seconds", type=int, default=2)
    args = parser.parse_args()

    video = Path(args.video) if args.video else PROJECT_ROOT / "data" / "profile_1080p.mp4"
    if not video.exists():
        make_1080p_video(video, args.seconds)
    frame, _, _ = frame_at(video, 0.5)
    print(f"Profiling on {video.name} ({frame.shape[1]}x{frame.shape[0]})\n")

    registry = load_registry()
    rows = []

    # Decode: full read vs grab-skip (what frame skipping uses).
    cap = cv2.VideoCapture(str(video))
    rows.append(("decode read() 1080p", timeit(lambda: cap.read())))
    rows.append(("decode grab() skip 1080p", timeit(lambda: cap.grab())))
    cap.release()

    # Detection at several input sizes.
    det_entry = get_model(registry, "yolo11n", model_type="detector")
    for size in (640, 480, 320):
        detector = YoloOnnxDetector(weights_path(det_entry), classes=[0, 2], imgsz=size)
        rows.append((f"detect yolo11n imgsz={size}", timeit(lambda: detector.detect(frame), repeats=3)))

    # Person Re-ID on one crop (fixed batch 16 internally).
    reid_entry = get_model(registry, "osnet_x0_25", "reid", "person")
    reid = OsnetOnnxReID(weights_path(reid_entry))
    crop = frame[300:800, 200:400]
    rows.append(("person ReID embed_track (1 crop)", timeit(lambda: reid.embed_track([crop]), repeats=3)))

    # Plate OCR on a crop.
    ocr = RapidOcrEngine()
    plate = frame[700:760, 220:400]
    rows.append(("plate OCR (RapidOCR, 1 crop)", timeit(lambda: ocr.read(plate), repeats=3)))

    # The Hungarian match alone (should be tiny).
    gallery = Gallery(0.4, 0.05, 5, 1800)
    gallery.seed(np.random.rand(512).astype("float32"), 0.0, global_id=1)
    emb = np.random.rand(512).astype("float32")
    rows.append(("Hungarian match (1 track)", timeit(lambda: gallery.match_tracks(
        [{"track_key": "c:1", "embedding": emb}], "camA", 1.0), repeats=20)))

    # Replay frame access: open+seek per request vs persistent sequential read.
    rows.append(("replay frame_at open+seek", timeit(lambda: frame_at(video, 1.0), repeats=3)))
    cap = cv2.VideoCapture(str(video))
    rows.append(("replay sequential read (persistent)", timeit(lambda: cap.read())))
    cap.release()

    print(f"{'stage':38s} {'median ms':>10s}")
    print("-" * 50)
    for name, ms in rows:
        print(f"{name:38s} {ms:10.1f}")
    print("\nInterpretation: the largest rows are where optimisation pays off.")
    print("Note: in run logs, Re-ID + plate/OCR are timed inside the 'matching' stage,")
    print("so a big 'matching' number usually means embedding/OCR cost, not the Hungarian match.")


if __name__ == "__main__":
    main()