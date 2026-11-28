import sys, collections
from pathlib import Path
sys.path.insert(0, "src"); sys.path.insert(0, "tools")
import numpy as np
from multicam.labeling import get_dataset
from score_run import labelled_test, match_tracklets
def measure(run, block, windows):
    ds = get_dataset("ug_plaza_v1")
    label_of = labelled_test(ds, block, windows)
    keys, ident = match_tracklets(ds, label_of, Path(run))
    # unit: (labelled person, window); only people seen in 2+ cameras in that window
    units = collections.defaultdict(list)
    for n, p in label_of.items():
        if n in keys:
            units[(p, ds.tracklets[n]["window"])].append(n)
    cover, cams_joined = [], []
    by_id = collections.defaultdict(list)
    for (p, w), names in units.items():
        r = {n: ident[keys[n]] for n in names}
        conf = {n: r[n]["global_id"] for n in names if r[n].get("level") != "possible"}
        for n, g in conf.items():
            by_id[(g, w)].append(p)
        cams = {ds.tracklets[n]["camera"] for n in names}
        if len(cams) < 2: continue
        best = collections.Counter(conf.values()).most_common(1)
        g = best[0][0] if best else None
        cover.append(sum(1 for n in names if conf.get(n) == g) / len(names))
        joined = {ds.tracklets[n]["camera"] for n in names if conf.get(n) == g}
        cams_joined.append((len(joined) - 1) / (len(cams) - 1))
    purity_num = sum(collections.Counter(v).most_common(1)[0][1] for v in by_id.values())
    purity_den = sum(len(v) for v in by_id.values())
    return np.mean(cover), np.mean(cams_joined), purity_num / purity_den, len(cover)
import glob
W = "auto01,auto02,auto03,auto04,auto05,auto06,auto07".split(",")
for label, run, block, win in (
    ("DEV  before", "runs/dev_baseline_20261114_171158", "train", W),
    ("DEV  geometry", sorted(glob.glob("runs/dev_geometry_*"))[-1], "train", W),
    ("VAL  before", sorted(glob.glob("runs/val_baseline2_*"))[-1], "val", None),
    ("VAL  geometry", sorted(glob.glob("runs/val_geometry_*"))[-1], "val", None)):
    c, j, p, n = measure(run, block, win)
    print(f"{label:14s} people seen in 2+ cameras: {n:3d} | pieces under the person's main ID {c:.3f} | "
          f"extra cameras joined {j:.3f} | purity of app IDs {p:.3f}")
