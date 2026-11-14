#!/usr/bin/env python3
"""Add the windows of one tracklet dataset to another (for human labelling).

The unlabelled training minutes were cut into their own dataset
(ug_plaza_auto) for the automatic labels. To label them by hand, they must sit
in the SAME dataset as everything else, so the lookalike check can compare
them with every other window (duplicates in training, leaks into validation
and test). This copies the source windows' pictures, rows, first-guess groups
and cached appearance vectors into the target. Windows already in the target
are skipped, so running it twice is harmless. The source is left unchanged.

  python tools/merge_tracklets.py --source ug_plaza_auto --target ug_plaza_v1
"""

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

DATASETS = ROOT / "datasets" / "tracklets"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True)
    parser.add_argument("--target", required=True)
    args = parser.parse_args()
    source, target = DATASETS / args.source, DATASETS / args.target

    plan_s = json.loads((source / "plan.json").read_text(encoding="utf-8"))
    plan_t = json.loads((target / "plan.json").read_text(encoding="utf-8"))
    have = {w["window"] for w in plan_t["windows"]}
    windows = [w for w in plan_s["windows"] if w["window"] not in have and w.get("done")]
    names = {w["window"] for w in windows}
    if not windows:
        print("nothing to add")
        return

    rows = [r for r in csv.DictReader(open(source / "tracklets.csv", encoding="utf-8")) if r["window"] in names]
    moved = {r["tracklet"] for r in rows}
    crops = [r for r in csv.DictReader(open(source / "crops.csv", encoding="utf-8")) if r["tracklet"] in moved]
    for name in moved:
        if (source / "crops" / name).exists():
            shutil.copytree(source / "crops" / name, target / "crops" / name, dirs_exist_ok=True)
    for file, items in (("tracklets.csv", rows), ("crops.csv", crops)):
        with open(target / file, "a", newline="", encoding="utf-8") as handle:
            fields = next(csv.reader(open(target / file, encoding="utf-8")))
            csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore").writerows(items)

    labels_s = json.loads((source / "labels.json").read_text(encoding="utf-8")) if (source / "labels.json").exists() else {}
    path_t = target / "labels.json"
    labels_t = json.loads(path_t.read_text(encoding="utf-8"))
    for name in moved:
        if name in labels_s.get("tracklets", {}):
            labels_t["tracklets"][name] = labels_s["tracklets"][name]
    for window in names:
        state = dict(labels_s.get("windows", {}).get(window, {}), status="todo")
        labels_t["windows"][window] = state
        if window in labels_s.get("next", {}):
            labels_t["next"][window] = labels_s["next"][window]
    path_t.write_text(json.dumps(labels_t, indent=1), encoding="utf-8")

    for cache in source.glob("embeddings_*.npz"):  # cached vectors: no need to recompute
        data_s = np.load(cache, allow_pickle=False)
        keep = [i for i, n in enumerate(data_s["names"].tolist()) if n in moved]
        if not keep:
            continue
        other = target / cache.name
        if other.exists():
            data_t = np.load(other, allow_pickle=False)
            names_out = np.concatenate([data_t["names"], data_s["names"][keep]])
            vectors_out = np.concatenate([data_t["vectors"], data_s["vectors"][keep]])
        else:
            names_out, vectors_out = data_s["names"][keep], data_s["vectors"][keep]
        np.savez(other, names=names_out, vectors=vectors_out)

    plan_t["windows"] += windows
    (target / "plan.json").write_text(json.dumps(plan_t, indent=1), encoding="utf-8")
    print(f"added {len(windows)} windows ({', '.join(sorted(names))}): {len(rows)} tracklets, {len(crops)} pictures")


if __name__ == "__main__":
    main()
