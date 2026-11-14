#!/usr/bin/env python3
"""Learn the camera geometry of a site from the human labels (no clicking).

Every labelled moment where one person is seen by two cameras at once gives a
pair of matching foot points. From the TRAINING minutes only:

  1. homographies   one per camera pair, fitted robustly (RANSAC: random
                    small samples, keep the mapping most points agree with)
  2. evidence       how much more often each "same moment" mismatch and each
                    "one after the other" walking speed happens for the same
                    person than for different people (log likelihood ratio,
                    per bin, Laplace-smoothed)
  3. k              logistic fit of same/different on appearance distance:
                    converts log odds into appearance-distance units

Then the VALIDATION minutes report, for cross-camera pairs of labelled pieces,
precision and recall of appearance alone vs appearance + geometry at the
app's thresholds. Test minutes are never used here.

  python tools/fit_camera_geometry.py --dataset ug_plaza_v1 --manifest runs/<a run of these videos>/manifest.json
  -> models/geometry/<site>.json
"""

import argparse
import csv
import itertools
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import multicam.labeling as labeling  # noqa: E402
from multicam.geometry import CameraGeometry, interpolate_many  # noqa: E402
from multicam.registry import load_registry  # noqa: E402

SIM_EDGES = [0.0, 0.1, 0.2, 0.35, 0.6, 1.0, 2.0]   # body heights
SEQ_EDGES = [0.0, 0.05, 0.15, 0.3, 0.6, 1.0, 2.0]  # body heights per second


def logistic_slope(d, y, iterations=50):
    """Fit P(same) = sigmoid(a - k d) by Newton's method; returns (a, k)."""
    X = np.column_stack([np.ones_like(d), -d])
    w = np.zeros(2)
    for _ in range(iterations):
        p = 1.0 / (1.0 + np.exp(-(X @ w)))
        gradient = X.T @ (y - p)
        hessian = (X * (p * (1 - p))[:, None]).T @ X + 1e-6 * np.eye(2)
        w += np.linalg.solve(hessian, gradient)
    return float(w[0]), float(w[1])


def llr_table(values, same, edges, alpha=1.0):
    bins = np.searchsorted(edges, values, side="right") - 1
    n = len(edges)
    s = np.bincount(bins[same], minlength=n)[:n] + alpha
    d = np.bincount(bins[~same], minlength=n)[:n] + alpha
    return np.log(s / s.sum()) - np.log(d / d.sum()), s - alpha, d - alpha


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="ug_plaza_v1")
    parser.add_argument("--manifest", required=True, help="manifest.json of a run on these videos (sizes, names)")
    parser.add_argument("--model", default="person_reid_retail_0277")
    parser.add_argument("--also-models", default="",
                        help="other Re-ID models (comma-separated): fit their own k (distance scale) on the same pairs")
    parser.add_argument("--out", help="output JSON (default models/geometry/<dataset>.json)")
    parser.add_argument("--ransac-px", type=float, default=40.0)
    parser.add_argument("--fit-windows", default=None,
                        help="learn only from these training windows (keep others unseen as a development set)")
    args = parser.parse_args()

    entry = load_registry()["models"][args.model]
    thresholds = entry.get("thresholds") or {}
    strict, possible = float(thresholds.get("strict", 0.46)), float(thresholds.get("possible", 0.64))
    ds = labeling.get_dataset(args.dataset, embedder=None, model_name=args.model, thresholds=thresholds)
    identities, _ = ds.identities()
    owner = {n: k for k, v in identities.items() for n in v["tracklets"]}
    block = {n: identities[k]["block"] for n, k in owner.items()}
    feet = defaultdict(list)
    for r in csv.DictReader(open(ds.folder / "crops.csv", encoding="utf-8")):
        if r["tracklet"] in owner:
            x1, y1, x2, y2 = (float(r[k]) for k in ("x1", "y1", "x2", "y2"))
            feet[r["tracklet"]].append((float(r["time"]), (x1 + x2) / 2, y2, max(y2 - y1, 1.0)))
    paths = {n: np.array(sorted(v), dtype=np.float64) for n, v in feet.items() if len(v) >= 2}
    ds._ensure_vectors(list(paths))
    camera_of = {n: ds.tracklets[n]["camera"] for n in paths}
    fit_windows = set(args.fit_windows.split(",")) if args.fit_windows else None
    if fit_windows:  # the other training windows are neither fitted on nor scored here
        for n in list(paths):
            if block[n] == "train" and ds.tracklets[n]["window"] not in fit_windows:
                del paths[n]

    # 1. homographies from TRAINING moments seen by two cameras at once
    by_cam = defaultdict(list)
    for n in paths:
        if block[n] == "train":
            by_cam[camera_of[n]].append(n)
    homographies, report = {}, {}
    for ca, cb in itertools.combinations(ds.cameras, 2):
        src, dst = [], []
        for a in by_cam[ca]:
            for b in by_cam[cb]:
                if owner[a] != owner[b]:
                    continue
                pa, pb = paths[a], paths[b]
                if pa[0, 0] > pb[-1, 0] or pb[0, 0] > pa[-1, 0]:
                    continue
                x, y, _, valid = interpolate_many(pb, pa[:, 0])
                src += pa[valid][:, 1:3].tolist()
                dst += np.column_stack([x[valid], y[valid]]).tolist()
        if len(src) < 12:
            report[f"{ca}>{cb}"] = {"points": len(src), "used": False}
            continue
        m, mask = cv2.findHomography(np.float32(src), np.float32(dst), cv2.RANSAC, args.ransac_px)
        if m is None or int(mask.sum()) < 8:
            report[f"{ca}>{cb}"] = {"points": len(src), "used": False}
            continue
        inl = mask.ravel().astype(bool)
        mapped = cv2.perspectiveTransform(np.float32(src)[None], m)[0]
        err = np.linalg.norm(mapped - np.float32(dst), axis=1)
        homographies[f"{ca}>{cb}"] = m.tolist()
        report[f"{ca}>{cb}"] = {"points": len(src), "inliers": int(inl.sum()),
                                "median_error_px": round(float(np.median(err[inl])), 1), "used": True}
        print(f"{ca}>{cb}: {len(src)} matching foot points, {int(inl.sum())} agree, "
              f"median error {np.median(err[inl]):.1f} px")

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    cameras = {v["name"]: {k: v.get(k) for k in ("width", "height", "frame_count")}
               for v in manifest.get("videos", []) if v.get("name") in ds.cameras}
    missing = set(ds.cameras) - set(cameras)
    if missing:
        sys.exit(f"the manifest has no video for {sorted(missing)}")
    neutral = {"k": 1.0, "same_moment": {"edges": SIM_EDGES, "llr": [0.0] * len(SIM_EDGES)},
               "one_after": {"edges": SEQ_EDGES, "llr": [0.0] * len(SEQ_EDGES)}}
    geometry = CameraGeometry({"cameras": cameras, "homographies": homographies, "evidence": neutral})

    # 2. pairs of labelled pieces in different cameras, same window, per block
    pair_names = {}

    def pairs(blk):
        rows = []
        windows = defaultdict(list)
        for n in paths:
            if block[n] == blk and ds.vectors.get(n) is not None:
                windows[ds.tracklets[n]["window"]].append(n)
        for names in windows.values():
            for a, b in itertools.combinations(names, 2):
                if camera_of[a] == camera_of[b]:
                    continue
                s, t = (a, b) if paths[a][0, 0] <= paths[b][0, 0] else (b, a)  # t = the later one (the "new" track)
                sim = geometry.same_moment_error(camera_of[s], paths[s], camera_of[t], paths[t])
                seq = None
                if sim is None and paths[s][-1, 0] < paths[t][0, 0]:
                    seq = geometry.walking_speed(camera_of[s], paths[s][-1], camera_of[t], paths[t][0])
                d = 1.0 - float(ds.vectors[a] @ ds.vectors[b])
                rows.append((owner[a] == owner[b], d, np.nan if sim is None else sim, np.nan if seq is None else seq))
                pair_names.setdefault(blk, []).append((a, b))
        return np.array(rows, dtype=np.float64)

    started = time.time()
    train = pairs("train")
    val = pairs("val")
    print(f"\npairs: train {len(train)} ({int(train[:, 0].sum())} same), val {len(val)} ({int(val[:, 0].sum())} same) "
          f"[{time.time() - started:.0f} s]")

    same = train[:, 0] == 1
    a, k = logistic_slope(train[:, 1], train[:, 0])
    print(f"appearance: P(same) = sigmoid({a:.2f} - {k:.2f} x distance)")
    has_sim = ~np.isnan(train[:, 2])
    has_seq = ~np.isnan(train[:, 3])
    sim_llr, sim_s, sim_d = llr_table(train[has_sim, 2], same[has_sim], np.array(SIM_EDGES))
    seq_llr, seq_s, seq_d = llr_table(train[has_seq, 3], same[has_seq], np.array(SEQ_EDGES))
    print("\nsame moment, mismatch in body heights   same / different   worth (distance units)")
    for i, e in enumerate(SIM_EDGES):
        upper = SIM_EDGES[i + 1] if i + 1 < len(SIM_EDGES) else float("inf")
        print(f"  {e:4.2f} - {upper:<5}  {int(sim_s[i]):6d} / {int(sim_d[i]):6d}   {sim_llr[i] / k:+.3f}")
    print("one after the other, body heights per s   same / different   worth (distance units)")
    for i, e in enumerate(SEQ_EDGES):
        upper = SEQ_EDGES[i + 1] if i + 1 < len(SEQ_EDGES) else float("inf")
        print(f"  {e:4.2f} - {upper:<5}  {int(seq_s[i]):6d} / {int(seq_d[i]):6d}   {seq_llr[i] / k:+.3f}")

    data = {"site": args.dataset, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "source": f"human labels of datasets/tracklets/{args.dataset}, TRAINING minutes only",
            "fit_windows": sorted(fit_windows) if fit_windows else "all training windows",
            "cameras": cameras, "homographies": homographies, "pairs": report,
            "evidence": {"k": k, "a": a, "min_shift": -0.6, "max_shift": 0.4,
                         "prior_same": round(float(same.mean()), 5),
                         "same_moment": {"edges": SIM_EDGES, "llr": sim_llr.round(4).tolist(), "min_samples": 3,
                                         "same": sim_s.tolist(), "different": sim_d.tolist()},
                         "one_after": {"edges": SEQ_EDGES, "llr": seq_llr.round(4).tolist(), "max_gap": 20.0,
                                       "same": seq_s.tolist(), "different": seq_d.tolist()}}}
    # the same evidence in other models' distance units (each model measures distance on its own scale)
    data["evidence"]["appearance"] = {args.model: {"k": k, "a": a, "prior_same": data["evidence"]["prior_same"]}}
    for other in [m.strip() for m in args.also_models.split(",") if m.strip()]:
        from multicam.registry import get_model
        from multicam.reid import build_reid
        registry = load_registry()
        embedder = build_reid(get_model(registry, other, "reid", "person"), {"device": "gpu"})
        other_ds = labeling.Dataset(ds.folder, embedder=embedder, model_name=other)
        names = sorted({n for a_, b_ in pair_names["train"] for n in (a_, b_)})
        other_ds._ensure_vectors(names)
        d_other = np.array([1.0 - float(other_ds.vectors[a_] @ other_ds.vectors[b_]) for a_, b_ in pair_names["train"]])
        a_o, k_o = logistic_slope(d_other, train[:, 0])
        data["evidence"]["appearance"][other] = {"k": k_o, "a": a_o, "prior_same": data["evidence"]["prior_same"]}
        print(f"{other}: P(same) = sigmoid({a_o:.2f} - {k_o:.2f} x distance)")
    fitted = CameraGeometry(data)

    # 3. validation: appearance alone vs appearance + geometry
    def shift(row):
        if not np.isnan(row[2]):
            llr = fitted._lookup(fitted.sim_edges, fitted.sim_llr, row[2])
        elif not np.isnan(row[3]):
            llr = fitted._lookup(fitted.seq_edges, fitted.seq_llr, row[3])
        else:
            return 0.0
        return float(np.clip(llr / fitted.k, *fitted.cap))

    vs = val[:, 0] == 1
    effective = val[:, 1] - np.array([shift(r) for r in val])
    table = {}
    print("\nVALIDATION pairs of labelled pieces in different cameras (same minute):")
    print("                         threshold   precision  recall   (same pairs found / wrong pairs accepted)")
    for name, values in (("appearance only", val[:, 1]), ("appearance + geometry", effective)):
        for label, t in (("strict", strict), ("possible", possible)):
            accept = values <= t
            tp, fp = int((accept & vs).sum()), int((accept & ~vs).sum())
            p = tp / max(tp + fp, 1)
            r = tp / max(int(vs.sum()), 1)
            table[f"{name} @ {label}"] = {"precision": round(p, 4), "recall": round(r, 4), "found": tp, "wrong": fp}
            print(f"  {name:22s} {label:8s} {t:.2f}   {p:8.3f}  {r:6.3f}   ({tp} / {fp})")
    covered = ~np.isnan(val[:, 2]) | ~np.isnan(val[:, 3])
    print(f"  geometry had something to say about {covered.mean():.0%} of the pairs "
          f"({(~np.isnan(val[:, 2])).sum()} same moment, {(~np.isnan(val[:, 3])).sum()} one after the other)")
    data["validation"] = table
    out = Path(args.out) if args.out else ROOT / "models" / "geometry" / f"{args.dataset}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=1), encoding="utf-8")
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
