"""Ground truth made by verifying a reference run (no box drawing needed).

Workflow:
  1. Run a careful "reference" analysis (e.g. bigger detector, more frames/s).
  2. Pick a short time window. Every track in it is listed with the ID the app
     gave it; the person only corrects mistakes (same label = same real person,
     "-" = not a real person/car).
  3. The reference boxes + corrected labels become ground_truth/<name>/.

Any later run - other models, frame rates, devices - is scored against it.
Runs sample different frames, so predictions are aligned to the nearest
ground-truth frame of the same camera by timestamp (within half a reference
frame interval) before the usual metrics are computed.

Files in ground_truth/<name>/:
  objects.csv  camera_id, frame_index, timestamp, global_id, class, x, y, w, h
  frames.csv   camera_id, frame_index, timestamp  (every reference frame in the
               window, including empty ones, so false detections are counted)
  labels.csv   track_key, label, global_id, predicted_global_id
  source.json  reference run, window, label count, creation time
"""

import csv
import json
import re
import time
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path

from .config import PROJECT_ROOT

GT_ROOT = PROJECT_ROOT / "ground_truth"
EXCLUDE_LABELS = {"-", "x", "none", "ignore", "not a person"}


def _read(path):
    path = Path(path)
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def safe_name(name):
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name or "").strip())[:60]
    if not name:
        raise ValueError("Give the ground-truth set a name.")
    return name


def list_sets():
    """Ground-truth sets on disk (folders with objects.csv)."""
    if not GT_ROOT.exists():
        return []
    sets = []
    for folder in sorted(GT_ROOT.iterdir()):
        if folder.is_dir() and (folder / "objects.csv").exists():
            source = folder / "source.json"
            info = json.loads(source.read_text(encoding="utf-8")) if source.exists() else {}
            sets.append({"name": folder.name, **info})
    return sets


def candidates(run_dir, start, end):
    """Tracks of a run inside [start, end] seconds, grouped by predicted ID."""
    run_dir = Path(run_dir)
    identities = {r["track_key"]: r for r in _read(run_dir / "identities.csv")}
    spans = {}
    for row in _read(run_dir / "tracks.csv"):
        t = float(row["timestamp"])
        if t < start or t > end:
            continue
        span = spans.setdefault(row["track_key"], {"track_key": row["track_key"], "camera": row["camera"],
                                                   "class": row["class"], "first": t, "last": t, "boxes": 0})
        span["first"] = min(span["first"], t)
        span["last"] = max(span["last"], t)
        span["boxes"] += 1
    out = []
    for key, span in spans.items():
        identity = identities.get(key, {})
        span["predicted_global_id"] = identity.get("global_id", "")
        span["matched_by"] = identity.get("matched_by", "")
        out.append(span)
    out.sort(key=lambda s: (str(s["predicted_global_id"]).zfill(9), s["camera"], s["first"]))
    return out


def build(run_dir, name, labels, start, end):
    """Write ground_truth/<name>/ from a reference run and corrected labels.

    labels: {track_key: label string}. Tracks without a label keep their
    predicted ID; tracks labelled "-" are left out (false detections).
    """
    run_dir = Path(run_dir)
    name = safe_name(name)
    folder = GT_ROOT / name
    folder.mkdir(parents=True, exist_ok=True)
    identities = {r["track_key"]: r for r in _read(run_dir / "identities.csv")}
    spans = candidates(run_dir, start, end)

    final_label = {}
    for span in spans:
        key = span["track_key"]
        label = str(labels.get(key, "")).strip()
        if not label:
            label = f"id{span['predicted_global_id']}" if span["predicted_global_id"] != "" else f"track:{key}"
        if label.lower() in EXCLUDE_LABELS:
            continue
        final_label[key] = label
    numbering = {label: index + 1 for index, label in enumerate(sorted(set(final_label.values())))}

    objects = []
    for row in _read(run_dir / "tracks.csv"):
        t = float(row["timestamp"])
        key = row["track_key"]
        if t < start or t > end or key not in final_label:
            continue
        x1, y1, x2, y2 = (float(row[k]) for k in ("x1", "y1", "x2", "y2"))
        objects.append({"camera_id": row["camera"], "frame_index": row["frame_index"], "timestamp": t,
                        "global_id": numbering[final_label[key]], "class": row["class"],
                        "x": round(x1, 1), "y": round(y1, 1), "w": round(x2 - x1, 1), "h": round(y2 - y1, 1)})
    frames = [{"camera_id": r["camera"], "frame_index": r["frame_index"], "timestamp": float(r["timestamp"])}
              for r in _read(run_dir / "frames.csv") if start <= float(r["timestamp"]) <= end]

    def write(path, fields, rows):
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    write(folder / "objects.csv", ["camera_id", "frame_index", "timestamp", "global_id", "class",
                                   "x", "y", "w", "h"], objects)
    write(folder / "frames.csv", ["camera_id", "frame_index", "timestamp"], frames)
    write(folder / "labels.csv", ["track_key", "label", "global_id", "predicted_global_id"],
          [{"track_key": k, "label": v, "global_id": numbering[v],
            "predicted_global_id": identities.get(k, {}).get("global_id", "")}
           for k, v in sorted(final_label.items())])
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8")) \
        if (run_dir / "manifest.json").exists() else {}
    source = {"reference_run": run_dir.name, "reference_name": manifest.get("analysis_name"),
              "start": start, "end": end, "people_and_cars": len(numbering),
              "tracks": len(final_label), "boxes": len(objects),
              "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    (folder / "source.json").write_text(json.dumps(source, indent=2), encoding="utf-8")
    plates = folder / "plates.csv"
    if not plates.exists():
        plates.write_text("global_id,plate_text\n", encoding="utf-8")
    return {"name": name, **source}


def align(tracks, gt_dir):
    """Map predicted rows onto the reference frames (nearest timestamp, same camera).

    Returns (aligned_rows, info). Rows farther than half a reference frame
    interval from any reference frame, or outside the window, are dropped;
    when several predicted frames map to one reference frame only the closest
    is kept, so a faster frame rate is not double-counted.
    """
    frames = _read(Path(gt_dir) / "frames.csv")
    if not frames:
        return tracks, {"aligned": False}
    by_camera = defaultdict(list)
    for row in frames:
        by_camera[row["camera_id"]].append((float(row["timestamp"]), row["frame_index"]))
    tolerance = {}
    for camera, items in by_camera.items():
        items.sort()
        gaps = sorted(b[0] - a[0] for a, b in zip(items, items[1:]) if b[0] > a[0])
        tolerance[camera] = (gaps[len(gaps) // 2] / 2.0) if gaps else 0.1
    pred_frames = defaultdict(set)
    for row in tracks:
        pred_frames[row["camera"]].add((float(row["timestamp"]), row["frame_index"]))
    chosen = {}
    for camera, items in pred_frames.items():
        reference = by_camera.get(camera)
        if not reference:
            continue
        times = [t for t, _ in reference]
        best = {}
        for t, index in items:
            position = bisect_left(times, t)
            for j in (position - 1, position):
                if 0 <= j < len(times):
                    gap = abs(times[j] - t)
                    if gap <= tolerance[camera] and (reference[j][1] not in best or gap < best[reference[j][1]][0]):
                        best[reference[j][1]] = (gap, index)
        for ref_index, (_, pred_index) in best.items():
            chosen[(camera, pred_index)] = ref_index
    aligned = []
    for row in tracks:
        ref_index = chosen.get((row["camera"], row["frame_index"]))
        if ref_index is not None:
            aligned.append(dict(row, frame_index=ref_index))
    return aligned, {"aligned": True, "predicted_rows": len(tracks), "evaluated_rows": len(aligned),
                     "reference_frames": len(frames)}
