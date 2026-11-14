#!/usr/bin/env python3
"""More training people without more human labelling ("pseudo-labels").

Human labels cover 8 of the 22 training minutes. The unlabelled minutes in
between are cut into tracklets (tools/make_tracklets.py --name ug_plaza_auto
--starts ...) and grouped automatically by Intel 0277 with the same rule the
labelling page proposes (average distance below the strict threshold, never two
pieces seen at once in one camera). The app's confident cross-camera links were
right 41 times out of 42 on the human answer key, so these groups are mostly
right, but not always: they are labelled as automatic everywhere.

Safety rules (each one stated in dataset.json):
  merge      the same person in two automatic windows: joined when their
             average appearance is closer than --merge
  duplicate  an automatic person this close to a human-labelled TRAINING person
             may be the same person under two numbers: dropped (--duplicate)
  leak       an automatic person this close to any VALIDATION or TEST person
             may be a test person: dropped, so the test stays clean (--leak)

The output is the human dataset (train/val/test unchanged) plus the automatic
people added to train/ only, so every score stays comparable.

  python tools/make_pseudo_dataset.py --auto ug_plaza_auto --base ug_plaza_v1 --out ug_plaza_v1_plus
"""

import argparse
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

import multicam.labeling as labeling  # noqa: E402
from multicam.registry import load_registry, weights_path  # noqa: E402
from multicam.reid import OsnetOnnxReID  # noqa: E402


def unit(v):
    return v / max(float(np.linalg.norm(v)), 1e-12)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--auto", default="ug_plaza_auto")
    parser.add_argument("--base", default="ug_plaza_v1")
    parser.add_argument("--out", default="ug_plaza_v1_plus")
    parser.add_argument("--model", default="person_reid_retail_0277")
    parser.add_argument("--merge", type=float, default=0.40)
    parser.add_argument("--duplicate", type=float, default=0.46)
    parser.add_argument("--leak", type=float, default=0.55)
    parser.add_argument("--min-pictures", type=int, default=8)
    parser.add_argument("--device", default="gpu")
    args = parser.parse_args()

    entry = load_registry()["models"][args.model]
    embedder = OsnetOnnxReID(weights_path(entry), device=args.device, input_format=entry.get("input_format", "imagenet_rgb"))
    plan_path = labeling.DATASETS / args.auto / "plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if plan.get("purpose") != "automatic labels":  # keep it out of the Label page's default choice
        plan["purpose"] = "automatic labels"
        plan_path.write_text(json.dumps(plan, indent=1), encoding="utf-8")
    ds = labeling.get_dataset(args.auto, embedder=embedder, model_name=args.model, thresholds=entry.get("thresholds"))

    # 1. automatic groups per window (the labelling page's first guess, unchecked)
    groups = defaultdict(list)
    for window in [w["window"] for w in ds.windows()]:
        ds.window_view(window)
        for name, person in ds.labels["tracklets"].items():
            if ds.tracklets.get(name, {}).get("window") == window and person != labeling.JUNK:
                groups[person].append(name)
    people = sorted(groups)
    vectors = {p: unit(np.mean([ds.vectors[n] for n in groups[p] if ds.vectors.get(n) is not None], axis=0))
               for p in people if any(ds.vectors.get(n) is not None for n in groups[p])}
    people = [p for p in people if p in vectors]
    print(f"automatic groups: {len(people)} in {len(ds.windows())} windows")

    # 2. the same person in two automatic windows -> one person
    parent = {p: p for p in people}

    def find(p):
        while parent[p] != p:
            parent[p] = parent[parent[p]]
            p = parent[p]
        return p

    matrix = np.stack([vectors[p] for p in people])
    window_of = {p: ds.tracklets[groups[p][0]]["window"] for p in people}
    d = 1.0 - matrix @ matrix.T
    merged = 0
    for i, j in zip(*np.where(np.triu(d < args.merge, 1))):
        a, b = people[i], people[j]
        if window_of[a] != window_of[b] and find(a) != find(b):
            parent[find(a)] = find(b)
            merged += 1
    identities = defaultdict(list)
    for p in people:
        identities[find(p)] += groups[p]

    # 3. compare with the human-labelled people (Intel 0277 features of every exported picture)
    data = ROOT / "datasets" / "reid" / args.base
    f = np.load(data / f"features_{args.model}.npz")
    human = {}
    for split in ("train", "val_query", "val_gallery", "test_query", "test_gallery"):
        block = split.split("_")[0]
        for person in np.unique(f[f"{split}_id"]):
            human.setdefault((block, int(person)), []).append(f[f"{split}_x"][f[f"{split}_id"] == person])
    human = {k: unit(np.concatenate(v).mean(axis=0)) for k, v in human.items()}
    human_keys = list(human)
    human_matrix = np.stack([human[k] for k in human_keys])
    blocks = np.array([k[0] for k in human_keys])

    kept, reasons = {}, defaultdict(int)
    for root, names in identities.items():
        v = unit(np.mean([ds.vectors[n] for n in names if ds.vectors.get(n) is not None], axis=0))
        dist = 1.0 - human_matrix @ v
        pictures = sum(len(ds.tracklets[n]["files"]) for n in names)
        if dist[blocks != "train"].min() < args.leak:
            reasons["leak: looks like a validation/test person"] += 1
        elif dist[blocks == "train"].min() < args.duplicate:
            reasons["duplicate: looks like a human-labelled training person"] += 1
        elif pictures < args.min_pictures:
            reasons["too few pictures"] += 1
        else:
            kept[root] = names
    print(f"after merging across windows: {len(identities)} people ({merged} joins); kept {len(kept)}; "
          + ", ".join(f"{k}: {v}" for k, v in reasons.items()))

    # 4. export: the human dataset unchanged + automatic people in train/ only
    out = ROOT / "datasets" / "reid" / args.out
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(data, out, ignore=shutil.ignore_patterns("features_*", "adapter_*", "scores_*"))
    cam_index = {c: i + 1 for i, c in enumerate(ds.cameras)}
    first = 5001
    pictures, multi = 0, 0
    for number, root in enumerate(sorted(kept), start=first):
        tracklets = [ds.tracklets[n] for n in kept[root]]
        multi += len({t["camera"] for t in tracklets}) >= 2
        for t in tracklets:
            for k, (time_s, file) in enumerate(t["files"]):
                target = out / "train" / f"{number:04d}_c{cam_index[t['camera']]}s1_{int(round(time_s * 25)):06d}_{k:02d}.jpg"
                shutil.copyfile(ds.folder / file, target)
                pictures += 1
    summary = json.loads((out / "dataset.json").read_text(encoding="utf-8"))
    summary["dataset"] = args.out
    summary["automatic_people"] = {
        "source": f"datasets/tracklets/{args.auto} (unlabelled training minutes), grouped by {args.model}",
        "people": len(kept), "seen_in_2plus_cameras": multi, "pictures": pictures, "person_numbers": f"{first}+",
        "merge_below": args.merge, "duplicate_below": args.duplicate, "leak_below": args.leak,
        "dropped": dict(reasons),
        "rule": "automatic labels, not checked by a human; added to train only; validation and test are the human sets"}
    (out / "dataset.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"saved {out}: + {len(kept)} automatic people ({multi} in 2+ cameras), {pictures} pictures")


if __name__ == "__main__":
    main()
