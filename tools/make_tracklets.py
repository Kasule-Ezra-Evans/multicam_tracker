#!/usr/bin/env python3
"""Cut your own footage into clean single-person "tracklets".

A tracklet is a short piece of one person's track inside ONE camera, kept only
while nobody else overlaps them. Within a tracklet every crop is the same
person, which is why tracklets are useful for two things:

  1. Measuring Re-ID models (tools/reid_benchmark.py): two halves of the same
     tracklet must look alike; two tracklets visible at the same moment in the
     same camera are certainly different people.
  2. Building YOUR training dataset (step 3 of the plan): in the app's
     "Label people" page you only say which tracklets are the same person;
     the crops inside each tracklet are already grouped.

Block plan (default): the recording is cut into TRAIN / VALIDATION / TEST time
blocks with gaps between them (default minutes 0-22 / 24-28 / 30-35), each
sampled with evenly spaced one-minute windows. Because one person must never
appear in two sets, blocks are separated in time and a lookalike check
between blocks follows after labelling (src/multicam/labeling.py).

Purity rules (why a tracklet can be trusted):
  - the track is split whenever its box overlaps another person's box
    (that is where in-camera trackers swap people) and whenever the tracker
    lost the person and picked "them" up again;
  - boxes touching the picture edge are skipped (half a person);
  - boxes shorter than --min-height px are skipped (too small to recognise);
  - one crop every --every seconds, so crops are not near-duplicates.

Windows are processed one after another (all cameras of a window, then the
next) and saved as they finish, so finished windows can be labelled while the
rest is still being cut.

Output (git-ignored, it is footage of real people):
  datasets/tracklets/<name>/plan.json       blocks, windows and which are finished
  datasets/tracklets/<name>/crops/<tracklet>/<time>.jpg
  datasets/tracklets/<name>/tracklets.csv   tracklet, camera, window, block, start, end, crops
  datasets/tracklets/<name>/crops.csv       tracklet, file, time, x1, y1, x2, y2, conf

Usage:
  python tools/make_tracklets.py --name ug_plaza_v1                       # block plan
  python tools/make_tracklets.py --name first_try --windows 0.25,0.7      # old mode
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


def plan_windows(args, duration):
    """[(window name, block, start second)] for the run."""
    if args.starts:  # explicit windows (e.g. the unlabelled gaps between labelled windows)
        starts = [float(v) for v in args.starts.split(",") if v.strip()]
        names = ([n.strip() for n in args.names.split(",")] if args.names
                 else [f"auto{i + 1:02d}" for i in range(len(starts))])
        return [(name, args.block, start) for name, start in zip(names, starts)]
    if args.windows:
        fractions = [float(f) for f in args.windows.split(",") if f.strip()]
        return [(f"w{i}", "train", max(0.0, min(duration - args.seconds, duration * f)))
                for i, f in enumerate(fractions)]
    out = []
    for block, spec, count in (("train", args.train, args.train_windows), ("val", args.val, args.val_windows),
                               ("test", args.test, args.test_windows)):
        a, b = [float(v) * 60.0 for v in spec.split(",")]
        b = min(b, duration)
        room = max(0.0, b - a - args.seconds)
        for k in range(count):
            start = a + (room * k / (count - 1) if count > 1 else room / 2)
            out.append((f"{block}{k + 1:02d}", block, round(start, 1)))
    return out


def cut_window(detector, camera, window, block, start, args, out):
    """Tracklets of one camera in one window -> (tracklet rows, crop rows)."""
    info = probe_video(camera["path"])
    width, height = info["width"], info["height"]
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
    tracklet_rows, crop_rows = [], []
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
        tracklet_rows.append([name, camera["name"], window, block, round(crops[0][0], 2),
                              round(crops[-1][0], 2), len(crops)])
    return tracklet_rows, crop_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workspace", default=str(ROOT / "data" / "workspace.json"))
    parser.add_argument("--name", default="ug_plaza_v1")
    parser.add_argument("--detector", default="yolo11m")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--conf", type=float, default=0.4)
    parser.add_argument("--fps", type=float, default=6.0)
    parser.add_argument("--seconds", type=float, default=60.0, help="length of each window")
    parser.add_argument("--windows", default=None,
                        help="old mode: window starts as fractions of the recording (all 'train')")
    parser.add_argument("--starts", default=None,
                        help="explicit window starts in seconds (e.g. 90,270), all in --block")
    parser.add_argument("--names", default=None, help="names for the --starts windows (default auto01, auto02, ...)")
    parser.add_argument("--block", default="train", choices=["train", "val", "test"], help="block of the --starts windows")
    parser.add_argument("--append", action="store_true",
                        help="add the windows to an existing dataset instead of starting a new one")
    parser.add_argument("--train", default="0,22", help="train block, minutes")
    parser.add_argument("--val", default="24,28", help="validation block, minutes")
    parser.add_argument("--test", default="30,35", help="test block, minutes")
    parser.add_argument("--train-windows", type=int, default=8)
    parser.add_argument("--val-windows", type=int, default=2)
    parser.add_argument("--test-windows", type=int, default=3)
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
    duration = min(probe_video(c["path"])["duration_seconds"] for c in cameras)
    windows = plan_windows(args, duration)
    new = [{"window": w, "block": b, "start": s, "end": s + args.seconds, "done": False} for w, b, s in windows]
    if args.append and (out / "plan.json").exists():  # keep everything already cut and labelled
        plan = json.loads((out / "plan.json").read_text(encoding="utf-8"))
        have = {w["window"] for w in plan["windows"]}
        keep = [i for i, w in enumerate(windows) if w[0] not in have]
        windows, new = [windows[i] for i in keep], [new[i] for i in keep]
        offset = len(plan["windows"])
        plan["windows"] += new
    else:
        offset = 0
        plan = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": args.seconds, "fps": args.fps,
                "detector": f"{args.detector}@{args.imgsz}",
                "blocks": {"train": args.train, "val": args.val, "test": args.test},
                "cameras": [c["name"] for c in cameras], "windows": new}
        with open(out / "tracklets.csv", "w", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerow(["tracklet", "camera", "window", "block", "start", "end", "crops"])
        with open(out / "crops.csv", "w", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerow(["tracklet", "file", "time", "x1", "y1", "x2", "y2", "conf"])
    (out / "plan.json").write_text(json.dumps(plan, indent=1), encoding="utf-8")
    started = time.perf_counter()

    # Test windows first: they are also the answer key for scoring the app.
    priority = {"test": 0, "val": 1, "train": 2}
    order = sorted(range(len(windows)), key=lambda i: (priority.get(windows[i][1], 3), i))
    for index in order:
        window, block, start = windows[index]
        tracklet_rows, crop_rows = [], []
        for camera in cameras:
            rows, crops = cut_window(detector, camera, window, block, start, args, out)
            tracklet_rows += rows
            crop_rows += crops
            print(f"{window} ({block}, {start:.0f}-{start + args.seconds:.0f}s) {camera['name']}: "
                  f"{len(rows)} tracklets [{time.perf_counter() - started:.0f}s]", flush=True)
        with open(out / "tracklets.csv", "a", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerows(tracklet_rows)
        with open(out / "crops.csv", "a", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerows(crop_rows)
        plan["windows"][offset + index]["done"] = True
        (out / "plan.json").write_text(json.dumps(plan, indent=1), encoding="utf-8")
    print(f"done -> {out}")


if __name__ == "__main__":
    main()
