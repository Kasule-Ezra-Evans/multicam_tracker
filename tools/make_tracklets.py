#!/usr/bin/env python3
"""Cut your own footage into clean single-person "tracklets".

A tracklet is a short piece of one person's track inside ONE camera, kept only
while nobody else overlaps them. Within a tracklet every crop is the same
person, which is why tracklets are useful for two things:

  1. Measuring Re-ID models (tools/reid_benchmark.py): two halves of the same
     tracklet must look alike; two tracklets visible at the same moment in the
     same camera are certainly different people.
  2. Building YOUR training dataset (step 3 of the plan): you only have to say
     which tracklets in different cameras are the same person; the app has
     already grouped the crops inside each camera.

Purity rules (why a tracklet can be trusted):
  - the track is split whenever its box overlaps another person's box
    (that is where in-camera trackers swap people) and whenever the tracker
    lost the person and picked "them" up again;
  - boxes touching the picture edge are skipped (half a person);
  - boxes shorter than --min-height px are skipped (too small to recognise);
  - one crop every --every seconds, so crops are not near-duplicates.

Output (git-ignored, it is footage of real people):
  datasets/tracklets/<name>/crops/<tracklet>/<time>.jpg
  datasets/tracklets/<name>/tracklets.csv   tracklet, camera, window, start, end, crops
  datasets/tracklets/<name>/crops.csv       tracklet, file, time, x1, y1, x2, y2, conf

Usage:
  python tools/make_tracklets.py --name first_try --seconds 75 --windows 0.25,0.7
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402

from multicam.detectors import build_detector  # noqa: E402
from multicam.registry import load_registry, get_model  # noqa: E402
from multicam.trackers import build_tracker  # noqa: E402
from multicam.video import CameraReader, probe_video  # noqa: E402


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def overlaps_someone(box, others, threshold):
    return any(iou(box, other) > threshold for other in others)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workspace", default=str(ROOT / "data" / "workspace.json"))
    parser.add_argument("--name", default="first_try")
    parser.add_argument("--detector", default="yolo11m")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--conf", type=float, default=0.4)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--seconds", type=float, default=75.0, help="length of each window")
    parser.add_argument("--windows", default="0.25,0.7", help="window starts as fractions of the recording")
    parser.add_argument("--every", type=float, default=0.5, help="seconds between saved crops")
    parser.add_argument("--min-height", type=int, default=96)
    parser.add_argument("--min-crops", type=int, default=6)
    parser.add_argument("--overlap", type=float, default=0.05, help="IoU that counts as overlapping")
    parser.add_argument("--device", default="gpu")
    args = parser.parse_args()

    out = ROOT / "datasets" / "tracklets" / args.name
    (out / "crops").mkdir(parents=True, exist_ok=True)
    cameras = json.loads(Path(args.workspace).read_text(encoding="utf-8"))["cameras"]
    detector = build_detector(get_model(load_registry(), args.detector, model_type="detector"),
                              {"classes": [0], "imgsz": args.imgsz, "conf": args.conf,
                               "device": args.device, "rect_inference": True})
    fractions = [float(f) for f in args.windows.split(",") if f.strip()]
    tracklet_rows, crop_rows = [], []
    started = time.perf_counter()

    for camera in cameras:
        info = probe_video(camera["path"])
        width, height = info["width"], info["height"]
        duration = info["duration_seconds"]
        for window_index, fraction in enumerate(fractions):
            start = max(0.0, min(duration - args.seconds, duration * fraction))
            window = f"w{window_index}"
            reader = CameraReader(camera["id"], camera["path"], args.fps, decode_strategy="frames",
                                  time_windows=[[start, start + args.seconds]])
            tracker = build_tracker("bytetrack", {"process_fps": args.fps, "conf": args.conf,
                                                  "track_buffer_seconds": 1.0})
            segments = {}      # track_id -> current segment number
            open_crops = {}    # (track_id, segment) -> list of crop records
            last_saved = {}
            last_seen = {}     # track_id -> last time the tracker reported it
            for item in reader:
                frame = item["frame"]
                t = item["timestamp"]
                detections = detector.detect(frame)
                all_boxes = [d["box"] for d in detections]
                for det in tracker.update(detections):
                    tid = det["track_id"]
                    box = det["box"]
                    others = [b for b in all_boxes if iou(b, box) < 0.9]  # everyone but itself
                    segment = segments.setdefault(tid, 0)
                    if t - last_seen.get(tid, t) > 1.5 / args.fps:
                        segment = segments[tid] = segment + 1  # lost and re-found: may be someone else
                    last_seen[tid] = t
                    if overlaps_someone(box, others, args.overlap):
                        segments[tid] = segment + 1  # possible swap: start a fresh piece
                        continue
                    x1, y1, x2, y2 = box
                    if x1 <= 4 or y1 <= 4 or x2 >= width - 4 or y2 >= height - 4:
                        continue
                    if y2 - y1 < args.min_height:
                        continue
                    key = (tid, segment)
                    if t - last_saved.get(key, -1e9) < args.every:
                        continue
                    last_saved[key] = t
                    crop = frame[int(y1):int(y2), int(x1):int(x2)]
                    open_crops.setdefault(key, []).append((t, box, det["conf"], crop.copy()))
            kept = 0
            for (tid, segment), crops in open_crops.items():
                if len(crops) < args.min_crops:
                    continue
                name = f"{camera['name']}_{window}_{tid}_{segment}"
                folder = out / "crops" / name
                folder.mkdir(parents=True, exist_ok=True)
                for t, box, conf, crop in crops:
                    file = folder / f"{t:09.2f}.jpg"
                    cv2.imwrite(str(file), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    crop_rows.append([name, file.relative_to(out).as_posix(), round(t, 2),
                                      *[round(v, 1) for v in box], round(conf, 3)])
                tracklet_rows.append([name, camera["name"], window, round(crops[0][0], 2),
                                      round(crops[-1][0], 2), len(crops)])
                kept += 1
            print(f"{camera['name']} {window} ({start:.0f}-{start + args.seconds:.0f}s): {kept} tracklets "
                  f"[{time.perf_counter() - started:.0f}s]", flush=True)

    with open(out / "tracklets.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["tracklet", "camera", "window", "start", "end", "crops"])
        writer.writerows(tracklet_rows)
    with open(out / "crops.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["tracklet", "file", "time", "x1", "y1", "x2", "y2", "conf"])
        writer.writerows(crop_rows)
    print(f"{len(tracklet_rows)} tracklets, {len(crop_rows)} crops -> {out}")


if __name__ == "__main__":
    main()
