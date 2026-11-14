#!/usr/bin/env python3
"""Compare person Re-ID models on YOUR footage and calibrate their thresholds.

Input: tracklets made by tools/make_tracklets.py (clean single-person pieces).
Each tracklet is cut in two halves (earlier / later). Each half becomes one
appearance vector: the average of up to 3 evenly spaced crops, exactly like
the app does for a track.

  same-person pair      the two halves of one tracklet
  different-person pair halves of two tracklets that were visible at the SAME
                        time in the SAME camera (two people at once = two people)

A model is good when same-person pairs have small distances and
different-person pairs have large ones. Numbers reported per model:

  AUC        chance that a random same-person pair is closer than a random
             different-person pair (1.0 perfect, 0.5 coin flip)
  d-prime    (mean different - mean same) / pooled standard deviation: how many
             "spreads" apart the two groups are. Still informative when AUC is
             already 1.0 (bigger = safer gap, fewer mistakes on harder footage)
  hard gap   median over queries of (closest different person - own match),
             divided by the model's typical different-person distance
  Rank-1     for each earlier half, is its own later half the closest of all
             tracklets in that camera window?
  mAP        mean average precision of that ranking (rewards ranking the true
             match high even when it is not first)
  best F1    the best balance of precision and recall over all thresholds,
             and the threshold where it happens
  strict     threshold where only 1% of different-person pairs are accepted
             (false-match rate 1%), and the share of same-person pairs
             accepted there; the app uses it for CONFIDENT links
  possible   threshold where 5% of different-person pairs would be accepted
             (never above "loose"): links between strict and possible are
             shown as "possible" for a human to check
  loose      threshold that accepts 95% of same-person pairs
  switch     single-picture check used to catch in-camera swaps: the
             distance below which 99% of single pictures of the SAME person
             fall (compared with their track's average), and the share of
             pictures of a DIFFERENT person it catches
  ms/crop    speed on this laptop

Caveat: both halves of a tracklet come from the same camera, so this is
easier than matching across cameras. Use it to RANK models and to set safe
thresholds; the cross-camera answer key (step 2) gives the real numbers.

Calibration written to the registry with --write-registry (per model):
  strict    just below the closest different-person pair observed
            (zero observed false matches): CONFIDENT links
  possible  the 1% false-match point: links between strict and possible are
            shown to a human ("Is this the same person?")
  switch    99th percentile of single-picture same-person distances: the
            in-camera swap check
  margin    10% of the model's median different-person distance: how much
            closer than the runner-up a confident link must be

Usage:
  python tools/reid_benchmark.py --tracklets datasets/tracklets/first_try --write-registry
"""

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from multicam.registry import load_registry, weights_path  # noqa: E402
from multicam.reid import OsnetOnnxReID, adapter_path, build_reid, track_vector  # noqa: E402


def l2n(matrix):
    return matrix / np.maximum(np.linalg.norm(matrix, axis=-1, keepdims=True), 1e-12)


def candidates(registry, extra_dir):
    """(name, weights path, input format) for every model to compare."""
    out = []
    for name, entry in registry["models"].items():
        if entry.get("type") != "reid" or entry.get("domain", "person") != "person":
            continue
        if entry.get("backend") == "ensemble":
            out.append((name, None, "ensemble"))
            continue
        if entry.get("backend") not in ("onnx", "openvino_ir"):
            continue
        path = weights_path(entry)
        if path is not None and path.exists():
            out.append((name, path, entry.get("input_format", "imagenet_rgb")))
    if extra_dir:
        for path in sorted(Path(extra_dir).glob("*.onnx")):
            if all(path.stem != name for name, _, _ in out):
                out.append((path.stem, path, "imagenet_rgb"))
    return out


def load_tracklets(folder):
    tracklets = {row["tracklet"]: dict(row, start=float(row["start"]), end=float(row["end"]), crops=[])
                 for row in csv.DictReader(open(folder / "tracklets.csv", encoding="utf-8"))}
    for row in csv.DictReader(open(folder / "crops.csv", encoding="utf-8")):
        if row["tracklet"] in tracklets:
            tracklets[row["tracklet"]]["crops"].append((float(row["time"]), folder / row["file"]))
    for tracklet in tracklets.values():
        tracklet["crops"].sort()
    return tracklets


def pick(items, count=3):
    """Up to ``count`` evenly spaced items (what the app keeps per track)."""
    if len(items) <= count:
        return items
    index = np.linspace(0, len(items) - 1, count).round().astype(int)
    return [items[i] for i in index]


def build_pairs(tracklets):
    names = sorted(tracklets)
    halves = {}
    for name in names:
        crops = tracklets[name]["crops"]
        middle = len(crops) // 2
        halves[name] = (pick(crops[:middle]), pick(crops[middle:]))
    groups = defaultdict(list)
    for name in names:
        groups[(tracklets[name]["camera"], tracklets[name]["window"])].append(name)
    negatives = []
    for members in groups.values():
        for i in members:
            for j in members:
                a, b = tracklets[i], tracklets[j]
                if i != j and a["start"] <= b["end"] and b["start"] <= a["end"]:
                    negatives.append((i, j))
    return names, halves, groups, negatives


def threshold_stats(pos, neg):
    """Precision/recall/F1 over thresholds, plus the strict and loose points."""
    pos, neg = np.sort(pos), np.sort(neg)
    grid = np.unique(np.concatenate([pos, neg]))
    tp = np.searchsorted(pos, grid, side="right")
    fp = np.searchsorted(neg, grid, side="right")
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / len(pos)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    best = int(np.argmax(f1))
    strict = float(np.quantile(neg, 0.01))         # 1% of different-person pairs fall below
    possible = float(np.quantile(neg, 0.05))       # 5%: upper limit for a "possible" (human-checked) link
    loose = float(np.quantile(pos, 0.95))          # 95% of same-person pairs fall below
    return {
        "best_f1": round(float(f1[best]), 4), "best_f1_threshold": round(float(grid[best]), 4),
        "best_f1_precision": round(float(precision[best]), 4), "best_f1_recall": round(float(recall[best]), 4),
        "strict_threshold": round(strict, 4), "strict_recall": round(float(np.mean(pos <= strict)), 4),
        "loose_threshold": round(loose, 4), "loose_false_match_rate": round(float(np.mean(neg <= loose)), 4),
        "possible_threshold": round(min(possible, loose), 4),
        "possible_recall": round(float(np.mean(pos <= min(possible, loose))), 4),
    }


def auc(pos, neg):
    """Probability that a same-person distance is smaller than a different-person one."""
    neg = np.sort(neg)
    below = np.searchsorted(neg, pos, side="left")
    ties = np.searchsorted(neg, pos, side="right") - below
    return float(np.mean((len(neg) - below - ties + 0.5 * ties) / len(neg)))


def ranking(names, early, late, groups, tracklets):
    rank1, aps = [], []
    for members in groups.values():
        if len(members) < 2:
            continue
        gallery = np.stack([late[m] for m in members])
        for index, name in enumerate(members):
            distances = 1.0 - gallery @ early[name]
            order = np.argsort(distances)
            position = int(np.where(order == index)[0][0])
            rank1.append(position == 0)
            aps.append(1.0 / (position + 1))  # one true match -> AP = 1 / rank
    return float(np.mean(rank1)), float(np.mean(aps))


def evaluate(model, names, halves, groups, negatives, tracklets, cache):
    early, late = {}, {}
    files = sorted({str(p) for a, b in halves.values() for _, p in a + b})
    images = [cache.setdefault(f, cv2.imread(f)) for f in files]
    model.embed(images[:8])  # warm-up
    start = time.perf_counter()
    vectors = np.concatenate([model.embed(images[i:i + 32]) for i in range(0, len(images), 32)])
    ms = (time.perf_counter() - start) * 1000.0 / max(1, len(images))
    lookup = dict(zip(files, vectors))
    for name in names:
        a, b = halves[name]
        early[name] = track_vector(model, np.array([lookup[str(p)] for _, p in a]))
        late[name] = track_vector(model, np.array([lookup[str(p)] for _, p in b]))
    pos = np.array([1.0 - early[n] @ late[n] for n in names])
    neg = np.array([1.0 - early[i] @ late[j] for i, j in negatives])
    # single pictures vs a track's average (the in-camera swap check)
    single_pos = np.array([1.0 - early[n] @ lookup[str(p)] for n in names for _, p in halves[n][1]])
    single_neg = np.array([1.0 - early[i] @ lookup[str(p)] for i, j in negatives for _, p in halves[j][1]])
    switch = float(np.quantile(single_pos, 0.99))
    rank1, mean_ap = ranking(names, early, late, groups, tracklets)
    dprime = (neg.mean() - pos.mean()) / np.sqrt(0.5 * (neg.var() + pos.var()))
    hardest = defaultdict(lambda: np.inf)
    for (i, j), value in zip(negatives, neg):
        hardest[i] = min(hardest[i], value)
    own = dict(zip(names, pos))
    gaps = [(hardest[n] - own[n]) / np.median(neg) for n in names if np.isfinite(hardest[n])]
    result = {"auc": round(auc(pos, neg), 4), "dprime": round(float(dprime), 3),
              "hard_gap": round(float(np.median(gaps)), 4) if gaps else None,
              "fmr_at_0.4": round(float(np.mean(neg <= 0.4)), 4), "rank1": round(rank1, 4), "mAP": round(mean_ap, 4),
              "ms_per_crop": round(ms, 2), "same_median": round(float(np.median(pos)), 4),
              "different_median": round(float(np.median(neg)), 4),
              "switch_threshold": round(switch, 4), "switch_catch": round(float(np.mean(single_neg > switch)), 4),
              "calibrated": {"strict": round(float(np.floor(neg.min() * 100) / 100), 2),
                             "possible": round(float(np.quantile(neg, 0.01)), 2),
                             "switch": round(float(np.ceil(switch * 100) / 100), 2),
                             "margin": round(float(0.1 * np.median(neg)), 3)}}
    result.update(threshold_stats(pos, neg))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tracklets", default=str(ROOT / "datasets" / "tracklets" / "first_try"))
    parser.add_argument("--extra-onnx", default=None, help="folder with more ONNX Re-ID models to compare")
    parser.add_argument("--device", default="gpu")
    parser.add_argument("--only", default=None, help="comma-separated model names")
    parser.add_argument("--out", default=str(ROOT / "comparisons" / "reid.json"))
    parser.add_argument("--write-registry", action="store_true",
                        help="store each model's calibrated thresholds in models/registry.yaml")
    args = parser.parse_args()

    tracklets = load_tracklets(Path(args.tracklets))
    names, halves, groups, negatives = build_pairs(tracklets)
    print(f"{len(names)} tracklets in {len(groups)} camera windows: {len(names)} same-person pairs, "
          f"{len(negatives)} different-person pairs", flush=True)
    cache, results = {}, []
    wanted = set(args.only.split(",")) if args.only else None
    for name, path, input_format in candidates(load_registry(), args.extra_onnx):
        if wanted and name not in wanted:
            continue
        try:
            if input_format == "ensemble":
                model = build_reid(load_registry()["models"][name], {"device": args.device})
            else:
                model = OsnetOnnxReID(path, device=args.device, input_format=input_format,
                                      adapter=adapter_path(load_registry()["models"].get(name, {})))
            row = dict(model=name, device=model.device,
                       **evaluate(model, names, halves, groups, negatives, tracklets, cache))
        except Exception as error:  # one broken model must not stop the comparison
            print(f"  {name}: failed ({error})", flush=True)
            continue
        results.append(row)
        print(f"  {name:28s} AUC {row['auc']:.3f}  d' {row['dprime']:.2f}  gap {row['hard_gap']}  "
              f"FMR@0.4 {row['fmr_at_0.4']:.1%}  Rank-1 {row['rank1']:.3f}  mAP {row['mAP']:.3f}  "
              f"F1 {row['best_f1']:.3f}@{row['best_f1_threshold']:.3f}  strict {row['strict_threshold']:.3f}"
              f" (keeps {row['strict_recall']:.0%})  loose {row['loose_threshold']:.3f}  "
              f"switch {row['switch_threshold']:.3f} (catches {row['switch_catch']:.0%})  "
              f"{row['ms_per_crop']:.1f} ms/crop", flush=True)
    results.sort(key=lambda r: (r["auc"], r["dprime"]), reverse=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"tracklets": len(names), "different_pairs": len(negatives),
                               "camera_windows": len(groups), "models": results}, indent=2), encoding="utf-8")
    print(f"Saved {out}")
    if args.write_registry:
        from multicam.registry import save_registry
        registry = load_registry()
        for row in results:
            entry = registry["models"].get(row["model"])
            if entry is not None:
                entry["thresholds"] = dict(row["calibrated"], source=f"tools/reid_benchmark.py on {Path(args.tracklets).name}",
                                           dprime=row["dprime"])
        save_registry(registry)
        print("Calibrated thresholds written to models/registry.yaml")


if __name__ == "__main__":
    main()
