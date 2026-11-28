import sys, collections
from pathlib import Path
sys.path.insert(0, "src"); sys.path.insert(0, "tools")
from multicam.labeling import get_dataset
from score_run import labelled_test, match_tracklets
run = Path(sys.argv[1]); block = sys.argv[2]; windows = sys.argv[3].split(",") if len(sys.argv) > 3 else None
ds = get_dataset("ug_plaza_v1")
label_of = labelled_test(ds, block, windows)
keys, ident = match_tracklets(ds, label_of, run)
names = sorted(keys)
def conf(r): return r.get("level") != "possible"
stats = collections.defaultdict(lambda: [0, 0, 0])  # tp, fn, fp
for i, a in enumerate(names):
    for b in names[i+1:]:
        ta, tb = ds.tracklets[a], ds.tracklets[b]
        cross = ta["camera"] != tb["camera"]
        group = ("cross-camera" if cross else "same camera") + (", same minute" if ta["window"] == tb["window"] else ", minutes apart")
        ra, rb = ident[keys[a]], ident[keys[b]]
        same = label_of[a] == label_of[b]
        linked = ra["global_id"] == rb["global_id"] and keys[a] != keys[b] and conf(ra) and conf(rb) or keys[a] == keys[b]
        if same and linked: stats[group][0] += 1
        elif same: stats[group][1] += 1
        elif linked: stats[group][2] += 1
for g in sorted(stats):
    tp, fn, fp = stats[g]
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    print(f"{g:34s} precision {p:.3f}  recall {r:.3f}  F1 {2*p*r/max(p+r,1e-9):.3f}  (true links {tp+fn}, app links {tp+fp})")
