"""Wrong confident links in a run: did the two tracks overlap in time, which levels, how far apart?"""
import csv, sys, collections
from pathlib import Path
sys.path.insert(0, "src"); sys.path.insert(0, "tools")
import numpy as np
from multicam.labeling import get_dataset
from score_run import labelled_test, match_tracklets
run = Path(sys.argv[1]); windows = "auto01,auto02,auto03,auto04,auto05,auto06,auto07".split(",")
ds = get_dataset("ug_plaza_v1")
label_of = labelled_test(ds, "train", windows)
keys, ident = match_tracklets(ds, label_of, run)
span = {}
for r in csv.DictReader(open(run / "tracks.csv", encoding="utf-8")):
    t = float(r["timestamp"]); a = span.get(r["track_key"], (t, t)); span[r["track_key"]] = (min(a[0], t), max(a[1], t))
emb = {}
for r in csv.DictReader(open(run / "track_embeddings.csv", encoding="utf-8")):
    if r.get("embedding"):
        v = np.array([float(x) for x in r["embedding"].split(";")], np.float32); emb[r["track_key"]] = v / np.linalg.norm(v)
stats = collections.Counter(); dist_wrong, dist_right = [], []
names = sorted(keys)
for i, a in enumerate(names):
    for b in names[i + 1:]:
        ka, kb = keys[a], keys[b]
        if not ka or not kb or ka == kb:
            continue
        ra, rb = ident[ka], ident[kb]
        if ra["global_id"] != rb["global_id"] or "possible" in (ra.get("level"), rb.get("level")):
            continue
        same_cam = ds.tracklets[a]["camera"] == ds.tracklets[b]["camera"]
        right = label_of[a] == label_of[b]
        sa, sb = span[ka], span[kb]
        overlap = min(sa[1], sb[1]) - max(sa[0], sb[0]) > 0.5
        stats[("right" if right else "WRONG", "same cam" if same_cam else "cross", "overlap" if overlap else "no overlap")] += 1
        if ka in emb and kb in emb and not same_cam:
            (dist_right if right else dist_wrong).append(1 - float(emb[ka] @ emb[kb]))
for k in sorted(stats):
    print(k, stats[k])
print("cross-camera pair distance (direct track to track): wrong median %.3f, right median %.3f" % (np.median(dist_wrong), np.median(dist_right)))
