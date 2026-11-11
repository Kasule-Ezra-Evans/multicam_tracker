#!/usr/bin/env python3
"""Accuracy evaluation against optional ground truth.

Without ground truth only descriptive identity statistics are reported.
With ground_truth/objects.csv and plates.csv it computes detection
precision/recall, per-camera MOTA/IDF1/ID-switches, cross-camera link rates
and IDF1, plate accuracy and a match-threshold sweep.

Usage:
  python evaluate.py --run runs/<name> --ground-truth ground_truth
"""

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np  # noqa: E402

from multicam.plates import plate_edit_distance  # noqa: E402
from multicam.matching import Gallery, link_car  # noqa: E402


def read_csv(path):
    """Read a CSV into a list of dicts."""
    path = Path(path)
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def iou(a, b):
    """IoU of two [x1,y1,x2,y2] boxes."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def box_of(row):
    """Extract a numeric [x1,y1,x2,y2] box from a track (corners) or GT (x,y,w,h) row."""
    if "x1" in row:
        return [float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])]
    x, y, w, h = float(row["x"]), float(row["y"]), float(row["w"]), float(row["h"])
    return [x, y, x + w, y + h]


def detection_metrics(tracks, gt_objects):
    """Precision/recall at IoU 0.5 on processed frames, per class."""
    gt_by_frame = defaultdict(list)
    for row in gt_objects:
        gt_by_frame[(row["camera_id"], row["frame_index"])].append(row)
    tp = fp = fn = 0
    per_class = defaultdict(lambda: [0, 0, 0])
    frames = defaultdict(list)
    for row in tracks:
        frames[(row["camera"], row["frame_index"])].append(row)
    # Frames with ground truth but no prediction are misses too.
    for key in set(frames) | set(gt_by_frame):
        preds = frames.get(key, [])
        gts = gt_by_frame.get(key, [])
        used = set()
        for pred in preds:
            best, best_iou = None, 0.5
            for index, gt in enumerate(gts):
                if index in used or gt["class"] != pred["class"]:
                    continue
                score = iou(box_of(pred), box_of(gt))
                if score >= best_iou:
                    best, best_iou = index, score
            cls = pred["class"]
            if best is not None:
                used.add(best)
                tp += 1
                per_class[cls][0] += 1
            else:
                fp += 1
                per_class[cls][1] += 1
        fn += len(gts) - len(used)
        for index, gt in enumerate(gts):
            if index not in used:
                per_class[gt["class"]][2] += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": round(precision, 4), "recall": round(recall, 4),
            "tp": tp, "fp": fp, "fn": fn,
            "per_class": {c: {"precision": round(v[0] / (v[0] + v[1]), 4) if v[0] + v[1] else 0,
                              "recall": round(v[0] / (v[0] + v[2]), 4) if v[0] + v[2] else 0}
                          for c, v in per_class.items()}}


def tracking_metrics(tracks, gt_objects, id_field, cameras=None):
    """MOTA / IDF1 / ID switches with py-motmetrics.

    id_field selects the hypothesis ID column ('track_key' per camera,
    'global_id' for cross-camera). Returns a dict per camera (or 'all').
    """
    import motmetrics as mm
    gt_by = defaultdict(list)
    for row in gt_objects:
        gt_by[(row["camera_id"], row["frame_index"])].append(row)
    pred_by = defaultdict(list)
    for row in tracks:
        if row.get(id_field):
            pred_by[(row["camera"], row["frame_index"])].append(row)
    groups = cameras or sorted({k[0] for k in pred_by})
    results = {}
    for camera in groups:
        accumulator = mm.MOTAccumulator(auto_id=True)
        keys = sorted({k for k in set(gt_by) | set(pred_by) if k[0] == camera}, key=lambda k: int(k[1]))
        cam_gt = [g for k in keys for g in gt_by.get(k, [])]
        cam_pred = [p for k in keys for p in pred_by.get(k, [])]
        gt_codes = {label: i for i, label in enumerate(sorted({g["global_id"] for g in cam_gt}))}
        pred_codes = {label: i for i, label in enumerate(sorted({p[id_field] for p in cam_pred}))}
        for key in keys:
            gts, preds = gt_by.get(key, []), pred_by.get(key, [])
            gt_ids = [gt_codes[g["global_id"]] for g in gts]
            pred_ids = [pred_codes[p[id_field]] for p in preds]
            cost = np.full((len(gt_ids), len(pred_ids)), np.nan)
            for i, gt in enumerate(gts):
                for j, pred in enumerate(preds):
                    if gt["class"] == pred["class"]:
                        cost[i, j] = 1.0 - iou(box_of(gt), box_of(pred))
            accumulator.update(gt_ids, pred_ids, cost)
        summary = mm.metrics.create().compute(
            accumulator, metrics=["mota", "idf1", "num_switches"], name=camera)
        row = summary.loc[camera]
        results[camera] = {"mota": round(float(row["mota"]), 4),
                           "idf1": round(float(row["idf1"]), 4),
                           "id_switches": int(row["num_switches"])}
    return results


def track_gt_map(tracks, gt_objects):
    """Map each track_key to the ground-truth global ID it most often overlaps."""
    gt_by = defaultdict(list)
    for row in gt_objects:
        gt_by[(row["camera_id"], row["frame_index"])].append(row)
    votes = defaultdict(Counter)
    for row in tracks:
        for gt in gt_by.get((row["camera"], row["frame_index"]), []):
            if gt["class"] == row["class"] and iou(box_of(row), box_of(gt)) >= 0.5:
                votes[row["track_key"]][gt["global_id"]] += 1
    return {key: counter.most_common(1)[0][0] for key, counter in votes.items()}


def link_rates(tracks, identities, gt_map, class_filter=None, matched_by=None):
    """Correct/false link rates over pairs of tracks sharing a predicted global ID."""
    matched_by_map = {row["track_key"]: row["matched_by"] for row in identities}
    groups = defaultdict(list)
    for row in tracks:
        if not row.get("global_id"):
            continue
        if class_filter and row["class"] != class_filter:
            continue
        if matched_by and matched_by_map.get(row["track_key"]) != matched_by:
            continue
        groups[row["global_id"]].append(row["track_key"])
    correct = wrong = unknown = 0
    for keys in groups.values():
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                a, b = gt_map.get(keys[i]), gt_map.get(keys[j])
                if a is None or b is None:
                    unknown += 1
                elif a == b:
                    correct += 1
                else:
                    wrong += 1
    total = correct + wrong
    return {"correct_links": correct, "false_links": wrong, "unlabelled_pairs": unknown,
            "correct_link_rate": round(correct / total, 4) if total else None,
            "false_link_rate": round(wrong / total, 4) if total else None}


def plate_metrics(plates, identities, gt_plates, gt_map):
    """Exact-match accuracy, character error rate, unreadable rate, confusion."""
    gt_by_id = {row["global_id"]: row["plate_text"] for row in gt_plates}
    exact = cer_total = cer_len = compared = 0
    unreadable = 0
    confusion = Counter()
    for row in plates:
        truth_id = gt_map.get(row["track_key"])
        predicted = row["corrected_text"]
        if not predicted:
            unreadable += 1
        truth = gt_by_id.get(truth_id)
        if truth is None:
            continue
        compared += 1
        if predicted == truth:
            exact += 1
        distance = plate_edit_distance(predicted, truth)
        cer_total += distance
        cer_len += max(len(truth), 1)
        for predicted_char, truth_char in zip(predicted, truth):
            if predicted_char != truth_char:
                confusion[f"{truth_char}->{predicted_char}"] += 1
    return {"exact_match_accuracy": round(exact / compared, 4) if compared else None,
            "character_error_rate": round(cer_total / cer_len, 4) if cer_len else None,
            "unreadable_rate": round(unreadable / len(plates), 4) if plates else None,
            "compared": compared,
            "confusion_top": dict(confusion.most_common(12)),
            "look_alike_confusions": {k: v for k, v in confusion.items()
                                      if k.split("->")[0] + k.split("->")[1] in
                                      ("0O", "O0", "1I", "I1", "5S", "S5", "8B", "B8", "2Z", "Z2")}}


def threshold_sweep(embeddings, gt_map, thresholds, domain="person"):
    """Re-run gallery linking offline at each threshold; report link precision/recall."""
    rows = sorted([r for r in embeddings if r["embedding"] and r["class"] in
                   (("person",) if domain == "person" else ("car", "bus", "truck", "motorcycle"))],
                  key=lambda r: float(r["time"]))
    # True pairs: tracks of the same GT object.
    gt_groups = defaultdict(list)
    for row in rows:
        gt = gt_map.get(row["track_key"])
        if gt is not None:
            gt_groups[gt].append(row["track_key"])
    true_pairs = set()
    for keys in gt_groups.values():
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                true_pairs.add(frozenset((keys[i], keys[j])))
    results = []
    for threshold in thresholds:
        gallery = Gallery(threshold, 0.05, 5, 1e9, object_class=domain,
                          id_start=1 if domain == "person" else 1000000)
        predicted = {}
        for row in rows:
            embedding = np.array([float(v) for v in row["embedding"].split(";")], dtype=np.float32)
            if domain == "person":
                result = gallery.match_tracks([{"track_key": row["track_key"], "embedding": embedding}],
                                              row["camera"], float(row["time"]))[0]
            else:
                result = link_car({"track_key": row["track_key"], "plate": row["plate"] or None,
                                   "embedding": embedding}, gallery, row["camera"],
                                  float(row["time"]), vehicle_threshold=threshold)
            predicted[row["track_key"]] = result["global_id"]
        pred_groups = defaultdict(list)
        for key, gid in predicted.items():
            pred_groups[gid].append(key)
        pred_pairs = set()
        for keys in pred_groups.values():
            for i in range(len(keys)):
                for j in range(i + 1, len(keys)):
                    pred_pairs.add(frozenset((keys[i], keys[j])))
        correct = len(pred_pairs & true_pairs)
        precision = correct / len(pred_pairs) if pred_pairs else 0.0
        recall = correct / len(true_pairs) if true_pairs else 0.0
        results.append({"threshold": threshold, "precision": round(precision, 4),
                        "recall": round(recall, 4), "predicted_pairs": len(pred_pairs),
                        "true_pairs": len(true_pairs)})
    return results


def evaluate(run_dir, gt_dir=None, thresholds=None):
    """Compute all metrics for a run; returns a dict."""
    run_dir = Path(run_dir)
    tracks = read_csv(run_dir / "tracks.csv")
    identities = read_csv(run_dir / "identities.csv")
    plates = read_csv(run_dir / "plates.csv")
    embeddings = read_csv(run_dir / "track_embeddings.csv")
    # Relabel pre-stability frames with the final global ID.
    id_by_track = {row["track_key"]: row["global_id"] for row in identities}
    for row in tracks:
        if not row.get("global_id"):
            row["global_id"] = id_by_track.get(row["track_key"], "")

    result = {"descriptive": {
        "global_ids": len({r["global_id"] for r in identities}),
        "tracks": len(identities),
        "tracks_per_id": dict(Counter(r["global_id"] for r in identities)),
        "cameras_per_id": {gid: len(set(c for r in identities if r["global_id"] == gid
                                        for c in r["cameras"].split(",")))
                           for gid in {r["global_id"] for r in identities}},
    }}
    if not gt_dir or not (Path(gt_dir) / "objects.csv").exists():
        result["note"] = "No ground truth supplied; descriptive statistics only."
        return result

    gt_objects = read_csv(Path(gt_dir) / "objects.csv")
    gt_plates = read_csv(Path(gt_dir) / "plates.csv")
    if (Path(gt_dir) / "frames.csv").exists():
        # Ground truth from a reference run: line this run's frames up with
        # the reference frames by timestamp (they sample different frames).
        from multicam.groundtruth import align
        tracks, result["alignment"] = align(tracks, gt_dir)
        # Score only reference frames this run actually analysed (a 2 fps run
        # is not penalised for frames it never looked at).
        processed, _ = align(read_csv(run_dir / "frames.csv"), gt_dir)
        covered = {(r["camera"], r["frame_index"]) for r in processed}
        gt_objects = [g for g in gt_objects if (g["camera_id"], g["frame_index"]) in covered]
        result["alignment"]["reference_frames_covered"] = len(covered)
    gt_map = track_gt_map(tracks, gt_objects)
    result["detection"] = detection_metrics(tracks, gt_objects)
    result["tracking_per_camera"] = tracking_metrics(tracks, gt_objects, "track_key")
    result["cross_camera"] = {
        "idf1_all": _combined_idf1(tracks, gt_objects),
        "people": link_rates(tracks, identities, gt_map, class_filter="person"),
        "cars": link_rates(tracks, identities, gt_map, class_filter="car"),
        "cars_by_plate": link_rates(tracks, identities, gt_map, class_filter="car", matched_by="plate"),
        "cars_by_appearance": link_rates(tracks, identities, gt_map, class_filter="car", matched_by="appearance"),
    }
    result["plates"] = plate_metrics(plates, identities, gt_plates, gt_map)
    thresholds = thresholds or [0.2, 0.3, 0.4, 0.5, 0.6]
    result["threshold_sweep_person"] = threshold_sweep(embeddings, gt_map, thresholds, "person")
    result["threshold_sweep_vehicle"] = threshold_sweep(embeddings, gt_map, thresholds, "vehicle")
    return result


def _combined_idf1(tracks, gt_objects):
    """IDF1 over all cameras together using global IDs."""
    import motmetrics as mm
    gt_by = defaultdict(list)
    for row in gt_objects:
        gt_by[row["frame_index"]].append(row)
    pred_by = defaultdict(list)
    for row in tracks:
        if row.get("global_id"):
            pred_by[row["frame_index"]].append(row)
    accumulator = mm.MOTAccumulator(auto_id=True)
    for key in sorted(set(gt_by) | set(pred_by), key=lambda k: int(k)):
        gts, preds = gt_by.get(key, []), pred_by.get(key, [])
        # Namespace GT ids per camera so the same object in two cameras is one ID.
        cost = np.full((len(gts), len(preds)), np.nan)
        for i, gt in enumerate(gts):
            for j, pred in enumerate(preds):
                if gt["class"] == pred["class"] and gt["camera_id"] == pred["camera"]:
                    cost[i, j] = 1.0 - iou(box_of(gt), box_of(pred))
        accumulator.update([int(g["global_id"]) for g in gts], [int(p["global_id"]) for p in preds], cost)
    summary = mm.metrics.create().compute(accumulator, metrics=["idf1"], name="all")
    return round(float(summary.loc["all", "idf1"]), 4)


def main():
    """CLI entry: evaluate a run and write evaluation.json."""
    parser = argparse.ArgumentParser(description="Evaluate a run against ground truth.")
    parser.add_argument("--run", required=True)
    parser.add_argument("--ground-truth", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    result = evaluate(args.run, args.ground_truth)
    out = Path(args.out) if args.out else Path(args.run) / "evaluation.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()