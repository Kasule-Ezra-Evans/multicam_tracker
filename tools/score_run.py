#!/usr/bin/env python3
"""Score the APP against your labelled test windows (the answer key).

Your labels say which tracklets are the same person. The app's analysis says
which global ID each box got. Every labelled picture is matched to the app's
box at the same moment in the same camera (IoU >= 0.5), so each labelled
tracklet gets the app's ID. Then every PAIR of labelled tracklets is checked:

  true link        your labels say same person
  predicted link   the app gave both the same ID

  precision  of the app's links, the share that are right ("is #2 really #2?")
  recall     of the true links, the share the app found ("did we follow them?")
  F1         2PR / (P + R)

Reported for cross-camera pairs (the hard part) and same-camera pairs, twice:
  confident  only strong / new links count (what the journey and video show)
  all        "possible" links count too (what a reviewer is asked about)

  python tools/score_run.py --dataset ug_plaza_v1 --analyse          # run the app on the test minutes, then score
  python tools/score_run.py --dataset ug_plaza_v1 --run runs/<name>   # score an existing run
"""

import argparse
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from multicam.labeling import get_dataset  # noqa: E402


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def labelled_test(ds, block="test", windows=None):
    """tracklet -> person for done windows of one block (after cross-window merges).

    ``windows``: only these windows (e.g. the development minutes auto01-07).
    """
    identities, _ = ds.identities()
    keep = set(windows) if windows else None
    out = {}
    for person, ident in identities.items():
        if ident["block"] == block:
            for name in ident["tracklets"]:
                if keep is None or ds.tracklets[name]["window"] in keep:
                    out[name] = person
    return out


def analyse(ds, label_of, name, reid=None, thresholds=None, extra=None, workspace=None):
    """Run the app (current defaults) on just the labelled test windows."""
    from multicam.config import load_config
    from multicam.pipeline import Pipeline
    from multicam.video import probe_video
    windows = sorted({(ds.tracklets[t]["window"]) for t in label_of})
    spans = [(w["start"], w["end"]) for w in (ds.plan or {}).get("windows", []) if w["window"] in windows]
    if not spans:  # no plan file: the windows' own time span
        for window in windows:
            rows = [t for t in ds.tracklets.values() if t["window"] == window]
            spans.append((min(t["start"] for t in rows), max(t["end"] for t in rows)))
    workspace = json.loads(Path(workspace or ROOT / "data" / "workspace.json").read_text(encoding="utf-8"))
    cameras = [dict(c, info=probe_video(c["path"])) for c in workspace["cameras"]]
    config = load_config(overrides={"time_windows": [[a - 5.0, b + 5.0] for a, b in spans], "motion_gate": False,
                                            "reid": reid, "threshold_experiment": thresholds,
                                            **(extra or {})})
    run_dir = ROOT / "runs" / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}"
    print(f"Analysing {len(spans)} labelled windows -> {run_dir.name}", flush=True)
    Pipeline(config, cameras, run_dir=run_dir).run()
    return run_dir


def match_tracklets(ds, label_of, run_dir):
    """tracklet -> the app's track key (majority of IoU >= 0.5 box matches), and the identity rows."""
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    camera_id = {v.get("name"): v["camera_id"] for v in manifest.get("videos", [])}
    identities = {r["track_key"]: r for r in csv.DictReader(open(run_dir / "identities.csv", encoding="utf-8"))}
    boxes = defaultdict(list)  # (camera id, rounded time) -> [(box, track key)]
    for row in csv.DictReader(open(run_dir / "tracks.csv", encoding="utf-8")):
        t = float(row["timestamp"])
        boxes[(row["camera"], round(t * 4) / 4)].append(
            ([float(row[k]) for k in ("x1", "y1", "x2", "y2")], row["track_key"], t))
    crops = defaultdict(list)
    for row in csv.DictReader(open(ds.folder / "crops.csv", encoding="utf-8")):
        if row["tracklet"] in label_of:
            crops[row["tracklet"]].append((float(row["time"]), [float(row[k]) for k in ("x1", "y1", "x2", "y2")]))

    keys = {}
    for name, items in crops.items():
        cam = camera_id.get(ds.tracklets[name]["camera"])
        votes = Counter()
        for t, box in items:
            best, key = 0.5, None
            for slot in (round(t * 4) / 4 - 0.25, round(t * 4) / 4, round(t * 4) / 4 + 0.25):
                for other, track_key, t2 in boxes.get((cam, slot), []):
                    if abs(t2 - t) <= 0.3:
                        value = iou(box, other)
                        if value >= best:
                            best, key = value, track_key
            if key and key in identities:
                votes[key] += 1
        if votes:
            keys[name] = votes.most_common(1)[0][0]
    return keys, identities


def score(ds, label_of, run_dir):
    keys, identities = match_tracklets(ds, label_of, run_dir)
    assigned = {}  # tracklet -> (gid, confident)
    for name, key in keys.items():
        row = identities[key]
        level = row.get("level") or ("possible" if row.get("uncertain") == "True" else "strong")
        assigned[name] = (row["global_id"], level != "possible")

    names = sorted(assigned)
    result = {"labelled_tracklets": len(label_of), "matched_to_app": len(assigned)}
    for scope in ("cross_camera", "same_camera"):
        for mode in ("confident", "all"):
            tp = fp = fn = 0
            for i, a in enumerate(names):
                for b in names[i + 1:]:
                    same_cam = ds.tracklets[a]["camera"] == ds.tracklets[b]["camera"]
                    if (scope == "cross_camera") == same_cam:
                        continue
                    truth = label_of[a] == label_of[b]
                    (ga, ca), (gb, cb) = assigned[a], assigned[b]
                    predicted = ga == gb and (mode == "all" or (ca and cb))
                    tp += truth and predicted
                    fp += (not truth) and predicted
                    fn += truth and not predicted
            p = tp / (tp + fp) if tp + fp else None
            r = tp / (tp + fn) if tp + fn else None
            f1 = 2 * p * r / (p + r) if p and r else None
            result[f"{scope}_{mode}"] = {"precision": None if p is None else round(p, 4),
                                         "recall": None if r is None else round(r, 4),
                                         "f1": None if f1 is None else round(f1, 4),
                                         "true_links": tp + fn, "app_links": tp + fp}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--run", default=None, help="an existing run folder covering the test windows")
    parser.add_argument("--analyse", action="store_true", help="run the app on the test windows first")
    parser.add_argument("--name", default="answer_key")
    parser.add_argument("--reid", default=None, help="Re-ID model for --analyse (default: the app's choice)")
    parser.add_argument("--block", choices=["train", "val", "test"], default="test",
                        help="which labelled minutes to score: val while choosing, test once at the end "
                             "(train with --windows: development minutes the app was never tuned on)")
    parser.add_argument("--windows", default=None, help="only these labelled windows, comma-separated")
    parser.add_argument("--workspace", default=None,
                        help="the videos' workspace.json (default: the app's data/workspace.json)")
    parser.add_argument("--config", default=None,
                        help='experiment settings for --analyse, e.g. {"camera_geometry": "off"}')
    parser.add_argument("--thresholds", default=None,
                        help="experiment only, e.g. {\"strict\": 0.55} (default: the model's calibrated values)")
    args = parser.parse_args()
    ds = get_dataset(args.dataset)
    windows = [w.strip() for w in args.windows.split(",")] if args.windows else None
    label_of = labelled_test(ds, args.block, windows)
    if not label_of:
        sys.exit(f"No finished {args.block} windows yet: label them in the app (Label people) first.")
    thresholds = json.loads(args.thresholds) if args.thresholds else None
    extra = json.loads(args.config) if args.config else None
    run_dir = (analyse(ds, label_of, args.name, args.reid, thresholds, extra, args.workspace)
               if args.analyse or not args.run else Path(args.run))
    result = score(ds, label_of, run_dir)
    result["run"] = Path(run_dir).name
    result["block"], result["thresholds"] = args.block, thresholds
    result["windows"], result["config"] = windows, extra
    print(json.dumps(result, indent=1))
    out = ds.folder / "app_scores.json"
    history = json.loads(out.read_text()) if out.exists() else []
    history.append(dict(result, scored=time.strftime("%Y-%m-%d %H:%M:%S")))
    out.write_text(json.dumps(history, indent=1), encoding="utf-8")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
