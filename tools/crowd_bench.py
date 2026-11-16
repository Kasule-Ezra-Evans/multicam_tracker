#!/usr/bin/env python3
"""Crowd bench: which pictures of a person should the recogniser see, and how should they be combined?

Every recogniser we tried ends near d' 1.4 in dense crowds (Measurement 18), so this bench studies the
INPUT instead: for each human-labelled app track of a run (e.g. the development minutes auto01-07), it
re-cuts up to --per-track pictures from the original videos and records, per picture, how much of the
person is hidden and by whom (people in FRONT hide; people behind do not), whether the box is cut by the
frame edge, its height and sharpness. Each picture is described once by every member model of the
default ensemble, and the result is cached, so strategies are compared in seconds:

  python tools/crowd_bench.py extract --run runs/dev_baseline_20261114_171158 --dataset ug_plaza_v1 \\
      --block train --windows auto01,auto02,auto03,auto04,auto05,auto06,auto07 --out bench/dev
  python tools/crowd_bench.py score --cache bench/dev

The score: all pairs of labelled tracks in DIFFERENT cameras, same person vs different people: d',
AUC and recall at precision 0.98 (the share of true cross-camera links a threshold can accept while
19 of 20 or more of its links stay right), split into "same minute" and "minutes apart".
Use it on development minutes only; the test minutes and the user's footage are for final checks.
"""

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))


# ---------------------------------------------------------------- extraction

def covered_shares(own, others):
    """(share of own box covered by anyone, share covered by people IN FRONT): front = lower feet (larger y2)."""
    x1, y1, x2, y2 = own
    area = max(1e-6, (x2 - x1) * (y2 - y1))
    mask_all, mask_front = [], []
    for o in others:
        ix1, iy1, ix2, iy2 = max(x1, o[0]), max(y1, o[1]), min(x2, o[2]), min(y2, o[3])
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        mask_all.append((ix1, iy1, ix2, iy2))
        if o[3] > y2:
            mask_front.append((ix1, iy1, ix2, iy2))
    return _union_share(mask_all, own, area), _union_share(mask_front, own, area)


def _union_share(rects, own, area):
    """Exact share of ``own`` covered by the union of rectangles (small grid, people boxes are few)."""
    if not rects:
        return 0.0
    xs = sorted({own[0], own[2], *[r[0] for r in rects], *[r[2] for r in rects]})
    ys = sorted({own[1], own[3], *[r[1] for r in rects], *[r[3] for r in rects]})
    covered = 0.0
    for a, b in zip(xs, xs[1:]):
        for c, d in zip(ys, ys[1:]):
            cx, cy = (a + b) / 2, (c + d) / 2
            if any(r[0] <= cx <= r[2] and r[1] <= cy <= r[3] for r in rects):
                covered += (b - a) * (d - c)
    return min(1.0, covered / area)


def extract(args):
    import cv2
    from multicam.labeling import get_dataset
    from multicam.registry import get_model, load_registry
    from multicam.reid import build_reid
    from multicam.selection import crop_box, sharpness_score
    from score_run import labelled_test, match_tracklets

    run = Path(args.run)
    ds = get_dataset(args.dataset)
    label_of = labelled_test(ds, args.block, args.windows.split(",") if args.windows else None)
    keys, _ = match_tracklets(ds, label_of, run)
    votes = defaultdict(Counter)
    for tracklet, key in keys.items():
        if key:
            votes[key][label_of[tracklet]] += 1
    person_of = {}
    for key, c in votes.items():
        (person, n), = c.most_common(1)
        if n == sum(c.values()):            # tracks holding two labelled people are left out
            person_of[key] = person
    print(f"{len(label_of)} labelled pieces -> {len(person_of)} app tracks with one person "
          f"({len(votes) - len(person_of)} mixed tracks left out), {len(set(person_of.values()))} people")

    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    videos = {v["camera_id"]: v for v in manifest["videos"]}
    by_frame = defaultdict(list)            # (camera, frame) -> [(key, box)]
    rows_of = defaultdict(list)             # key -> [(frame, time, box)]
    for r in csv.DictReader(open(run / "tracks.csv", encoding="utf-8")):
        box = [float(r[k]) for k in ("x1", "y1", "x2", "y2")]
        by_frame[(r["camera"], int(r["frame_index"]))].append((r["track_key"], box))
        if r["track_key"] in person_of:
            rows_of[r["track_key"]].append((int(r["frame_index"]), float(r["timestamp"]), box))

    wanted = defaultdict(list)              # camera -> [(frame, key, box, time)]
    for key, rows in rows_of.items():
        rows.sort()
        picks = np.linspace(0, len(rows) - 1, min(args.per_track, len(rows))).round().astype(int)
        for i in sorted(set(picks.tolist())):
            frame, t, box = rows[i]
            wanted[key.split(":")[0]].append((frame, key, box, t))

    registry = load_registry()
    entry = registry["models"][args.model]
    members = entry["members"] if entry.get("backend") == "ensemble" else [args.model]
    models = [build_reid(get_model(registry, m, "reid", "person"), {"device": args.device}) for m in members]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta, vectors = [], [[] for _ in models]
    for camera, items in wanted.items():
        items.sort()
        info = videos[camera]
        cap = cv2.VideoCapture(info["path"])
        position, batch = -1, []

        def flush():
            crops = [c for c, _ in batch]
            for i, m in enumerate(models):
                v = m.embed(crops)
                v = v / np.linalg.norm(v, axis=1, keepdims=True)
                vectors[i].append(v.astype(np.float32))
            meta.extend(rec for _, rec in batch)
            batch.clear()

        for frame_index, key, box, t in items:
            if frame_index != position + 1 and not (position < frame_index <= position + 120):
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                position = frame_index - 1
            while position < frame_index - 1:
                cap.grab()
                position += 1
            ok, frame = cap.read()
            position += 1
            if not ok:
                continue
            crop = crop_box(frame, box)
            if crop.size == 0:
                continue
            others = [b for k, b in by_frame[(camera, frame_index)] if k != key]
            cover, front = covered_shares(box, others)
            margin = 2.0
            edge = not (box[0] > margin and box[1] > margin and box[2] < info["width"] - margin
                        and box[3] < info["height"] - margin)
            batch.append((crop.copy(), {"key": key, "person": person_of[key], "camera": camera, "time": t,
                                         "frame": frame_index, "height": box[3] - box[1],
                                         "width": box[2] - box[0], "cover": round(cover, 4),
                                         "front": round(front, 4), "edge": edge,
                                         "sharp": round(float(sharpness_score(crop)), 3)}))
            if len(batch) >= 64:
                flush()
        if batch:
            flush()
        cap.release()
        print(f"camera {info['name']}: {sum(1 for m in meta if m['camera'] == camera)} pictures", flush=True)
    window_of = {}
    for tracklet, key in keys.items():
        if key in person_of:
            window_of[key] = ds.tracklets[tracklet]["window"]
    for m in meta:
        m["window"] = window_of.get(m["key"], "")
    np.savez_compressed(out / "vectors.npz", **{f"m{i}": np.concatenate(v) for i, v in enumerate(vectors)})
    (out / "meta.json").write_text(json.dumps({"members": members, "weights": entry.get("member_weights"),
                                               "run": str(run), "pictures": meta}), encoding="utf-8")
    print(f"saved {len(meta)} pictures of {len(rows_of)} tracks -> {out}")


# ---------------------------------------------------------------- strategies

def load(cache):
    cache = Path(cache)
    info = json.loads((cache / "meta.json").read_text(encoding="utf-8"))
    data = np.load(cache / "vectors.npz")
    members = [data[f"m{i}"] for i in range(len(info["members"]))]
    weights = np.array(info.get("weights") or [1.0] * len(members), dtype=np.float32)
    return info, members, weights / weights.sum()


def track_vectors(info, members, weights, choose, combine="mean"):
    """One vector per track: choose(pictures) -> (indices, weights); each member averaged, then joined."""
    by_key = defaultdict(list)
    for i, m in enumerate(info["pictures"]):
        by_key[m["key"]].append(i)
    keys, vecs = [], []
    for key, idx in by_key.items():
        pics = [info["pictures"][i] for i in idx]
        pick, w = choose(pics)
        if not len(pick):
            continue
        rows = [idx[i] for i in pick]
        w = np.asarray(w, dtype=np.float32)[:, None]
        parts = []
        for mv, s in zip(members, np.sqrt(weights)):
            v = mv[rows]
            if combine == "medoid_trim" and len(rows) >= 4:      # drop the pictures furthest from the track's centre
                centre = (v * w).sum(0)
                centre /= np.linalg.norm(centre)
                keep = np.argsort(-(v @ centre))[: max(2, int(round(len(rows) * 0.75)))]
                v, ww = v[keep], w[keep]
            else:
                ww = w
            a = (v * ww).sum(0)
            parts.append(a / max(np.linalg.norm(a), 1e-9) * s)
        keys.append(key)
        vecs.append(np.concatenate(parts))
    return keys, np.stack(vecs)


def score(info, keys, vecs):
    first = {}
    for m in info["pictures"]:
        first.setdefault(m["key"], m)
    person = np.array([first[k]["person"] for k in keys])
    camera = np.array([first[k]["camera"] for k in keys])
    window = np.array([first[k]["window"] for k in keys])
    dist = 1.0 - vecs @ vecs.T
    iu = np.triu_indices(len(keys), 1)
    cross = camera[iu[0]] != camera[iu[1]]
    same = (person[iu[0]] == person[iu[1]])
    same_minute = window[iu[0]] == window[iu[1]]
    out = {}
    for name, mask in (("all", cross), ("same minute", cross & same_minute), ("minutes apart", cross & ~same_minute)):
        d, s = dist[iu][mask], same[mask]
        if s.sum() < 5:
            continue
        a, b = d[s], d[~s]
        dprime = (b.mean() - a.mean()) / np.sqrt(0.5 * (a.var() + b.var()))
        order = np.argsort(d)
        tp = np.cumsum(s[order])
        fp = np.cumsum(~s[order])
        precision = tp / np.maximum(tp + fp, 1)
        ok = np.where(precision >= 0.98)[0]
        recall = float(tp[ok[-1]] / s.sum()) if len(ok) else 0.0
        ranks = np.argsort(np.argsort(np.concatenate([a, b])))
        auc = 1.0 - (ranks[: len(a)].sum() - len(a) * (len(a) - 1) / 2) / (len(a) * len(b))
        out[name] = {"dprime": round(float(dprime), 3), "auc": round(float(auc), 4),
                     "recall_at_p98": round(recall, 3), "same_pairs": int(s.sum())}
    return out


def strategies(top_k=5, overlap=0.2):
    """name -> choose(pictures) returning (indices, weights)."""
    def app_like(pics):          # today's app: clean (anyone covers <= 20 %, not at the edge), best 5 by sharp x size
        clean = [i for i, p in enumerate(pics) if p["cover"] <= overlap and not p["edge"]]
        pool = clean or list(range(len(pics)))
        best = sorted(pool, key=lambda i: -(pics[i]["sharp"] * pics[i]["height"]))[:top_k]
        return best, [1.0] * len(best)

    def all_pictures(pics):
        return list(range(len(pics))), [1.0] * len(pics)

    def all_clean(pics):
        clean = [i for i, p in enumerate(pics) if p["cover"] <= overlap and not p["edge"]]
        pool = clean or list(range(len(pics)))
        return pool, [1.0] * len(pool)

    def front_only(pics):        # only people IN FRONT hide someone; a person behind does not
        clean = [i for i, p in enumerate(pics) if p["front"] <= overlap and not p["edge"]]
        pool = clean or list(range(len(pics)))
        best = sorted(pool, key=lambda i: -(pics[i]["sharp"] * pics[i]["height"]))[:top_k]
        return best, [1.0] * len(best)

    def front_all(pics):
        clean = [i for i, p in enumerate(pics) if p["front"] <= overlap and not p["edge"]]
        pool = clean or list(range(len(pics)))
        return pool, [1.0] * len(pool)

    def visible_weighted(pics):  # every picture, weighted by how much of the person is visible
        w = [max(0.02, 1.0 - p["front"]) ** 2 * (0.5 if p["edge"] else 1.0) for p in pics]
        return list(range(len(pics))), w

    def most_visible(pics):      # the k least-hidden pictures, ties by size
        best = sorted(range(len(pics)), key=lambda i: (pics[i]["front"] + 0.5 * pics[i]["edge"],
                                                       -pics[i]["height"]))[:top_k]
        return best, [1.0] * len(best)

    return {"app today (clean, best 5 by sharpness x size)": app_like,
            "all pictures, plain average": all_pictures,
            "all clean pictures": all_clean,
            "front-only rule, best 5": front_only,
            "front-only rule, all": front_all,
            "all, weighted by visibility": visible_weighted,
            "5 least hidden": most_visible}


def score_cmd(args):
    info, members, weights = load(args.cache)
    pics = info["pictures"]
    print(f"{len(pics)} pictures, {len({p['key'] for p in pics})} tracks, {len({p['person'] for p in pics})} people; "
          f"{np.mean([p['cover'] > 0.2 for p in pics]):.0%} covered > 20 % by anyone, "
          f"{np.mean([p['front'] > 0.2 for p in pics]):.0%} by someone in front, "
          f"{np.mean([p['edge'] for p in pics]):.0%} at the edge")
    rows = []
    for name, choose in strategies().items():
        for combine in ("mean", "medoid_trim"):
            keys, vecs = track_vectors(info, members, weights, choose, combine)
            s = score(info, keys, vecs)
            rows.append((name + ("" if combine == "mean" else " + drop outliers"), s))
    head = f"{'strategy':52s}" + "".join(f" | {g:^28s}" for g in ("all cross-camera", "same minute", "minutes apart"))
    print(head)
    print(f"{'':52s}" + " | d'     AUC    recall@P98  " * 3)
    for name, s in rows:
        line = f"{name:52s}"
        for g in ("all", "same minute", "minutes apart"):
            v = s.get(g)
            line += f" | {v['dprime']:<6} {v['auc']:<6} {v['recall_at_p98']:<11}" if v else f" | {'-':28s}"
        print(line)
    if args.json:
        Path(args.json).write_text(json.dumps(dict(rows), indent=1), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--run", required=True)
    e.add_argument("--dataset", default="ug_plaza_v1")
    e.add_argument("--block", default="train")
    e.add_argument("--windows", default="auto01,auto02,auto03,auto04,auto05,auto06,auto07")
    e.add_argument("--model", default="person_reid_ensemble_r2")
    e.add_argument("--per-track", type=int, default=24)
    e.add_argument("--device", default="gpu")
    e.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("--cache", required=True)
    s.add_argument("--json")
    args = parser.parse_args()
    extract(args) if args.command == "extract" else score_cmd(args)


if __name__ == "__main__":
    main()
