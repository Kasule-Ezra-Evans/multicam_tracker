#!/usr/bin/env python3
"""Why did the app miss a true cross-camera link? (diagnosis on labelled minutes)

For every pair of labelled pieces that are the SAME person in DIFFERENT
cameras, look at the two app tracks they landed on and sort each missed link
by its most likely cause:

  too different        the two tracks' Re-ID distance is above "possible"
  not certain          between "strict" and "possible": the app may only
                       offer it as a possible link, and refuses it outright
                       if the person is already visible in another camera
  few clear pictures   distance below "strict", but a side has too few clean
                       pictures for a confident decision
  other                distance below "strict" with clear pictures: the rival
                       margin, the clothing check, or the assignment chose
                       another identity

Also prints how far apart same-person and different-person tracks are
(cross-camera, track level), and precision / recall of a plain distance
threshold, which shows what a threshold change could gain.

Use it on VALIDATION minutes (they are for choosing); the test minutes are
scored once at the end with tools/score_run.py.

  python tools/link_diagnosis.py --dataset ug_plaza_v1 --block val --run runs/<val run>
"""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import numpy as np  # noqa: E402

from multicam.labeling import get_dataset  # noqa: E402
from score_run import labelled_test, match_tracklets  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--block", choices=["train", "val", "test"], default="val")
    parser.add_argument("--windows", default=None, help="only these labelled windows (e.g. development minutes)")
    parser.add_argument("--min-clean-crops", type=int, default=2)
    args = parser.parse_args()

    ds = get_dataset(args.dataset)
    run = Path(args.run)
    label_of = labelled_test(ds, args.block, args.windows.split(",") if args.windows else None)
    keys, identities = match_tracklets(ds, label_of, run)
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    th = summary.get("match_thresholds") or {}
    strict, possible = float(th.get("strict", 0.46)), float(th.get("possible", 0.64))

    vectors = {}
    for row in csv.DictReader(open(run / "track_embeddings.csv", encoding="utf-8")):
        if row["class"] == "person" and row["embedding"]:
            vectors[row["track_key"]] = np.array([float(v) for v in row["embedding"].split(";")], np.float32)

    def distance(a, b):
        va, vb = vectors.get(keys.get(a)), vectors.get(keys.get(b))
        if va is None or vb is None:
            return None
        return float(1.0 - va @ vb / (np.linalg.norm(va) * np.linalg.norm(vb)))

    names = sorted(keys)
    same, different, causes, found = [], [], Counter(), 0
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ta, tb = ds.tracklets[a], ds.tracklets[b]
            if ta["camera"] == tb["camera"]:
                continue
            d = distance(a, b)
            if label_of[a] != label_of[b]:
                if d is not None:
                    different.append(d)
                continue
            if d is not None:
                same.append(d)
            ra, rb = identities[keys[a]], identities[keys[b]]
            if ra["global_id"] == rb["global_id"]:
                found += 1
                continue
            at_once = float(ta["start"]) < float(tb["end"]) and float(tb["start"]) < float(ta["end"])
            clear = all(int(float(r.get("clean_crops") or 0)) >= args.min_clean_crops for r in (ra, rb))
            if d is None:
                cause = "no Re-ID vector"
            elif d > possible:
                cause = "too different"
            elif d > strict:
                cause = "not certain"
            elif not clear:
                cause = "few clear pictures"
            else:
                cause = "other"
            causes[(cause, "visible at the same time" if at_once else "one after the other")] += 1

    true_links = found + sum(causes.values())
    print(f"{args.block}: {len(names)} labelled pieces matched to app tracks; thresholds strict {strict}, possible {possible}")
    print(f"true cross-camera links: {true_links}, found by the app (same ID): {found}")
    for (cause, when), n in sorted(causes.items(), key=lambda kv: -kv[1]):
        print(f"  missed: {cause:20s} {when:26s} {n}")
    same, different = np.array(same), np.array(different)
    q = lambda x, p: float(np.quantile(x, p)) if len(x) else float("nan")
    print(f"\ncross-camera track distances: same person median {q(same, .5):.3f} (90% below {q(same, .9):.3f}); "
          f"different people 1% below {q(different, .01):.3f}, 5% below {q(different, .05):.3f}  "
          f"({len(same)} same / {len(different)} different pairs)")
    print("plain threshold (pairs of tracks):  t   precision  recall")
    table = []
    for t in np.arange(0.40, 0.725, 0.025):
        tp, fp = int((same <= t).sum()), int((different <= t).sum())
        p = tp / (tp + fp) if tp + fp else float("nan")
        r = tp / len(same) if len(same) else float("nan")
        table.append({"t": round(float(t), 3), "precision": round(p, 4), "recall": round(r, 4)})
        print(f"                                  {t:.3f}  {p:8.3f}  {r:6.3f}")
    out = {"block": args.block, "run": run.name, "strict": strict, "possible": possible, "true_links": true_links,
           "found": found, "missed": {f"{c} / {w}": n for (c, w), n in causes.items()}, "threshold_table": table}
    target = ds.folder / f"link_diagnosis_{args.block}{'_dev' if args.windows else ''}.json"
    target.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"saved {target}")


if __name__ == "__main__":
    main()
