#!/usr/bin/env python3
"""Train OUR layer on top of a frozen Re-ID model (Intel 0277), on our people.

Intel 0277 is the best Re-ID model on our cameras, but it is published for
inference only, so its network cannot be retrained. What we can train is a
layer on top of it that re-shapes its 256 numbers so that pictures of the same
person (in OUR cameras) move closer and different people move apart.

Candidates (all learned from the TRAINING people only):
  none     Intel 0277 as it is (the baseline; it must stay a candidate)
  center   subtract the average of our cameras' features (unsupervised)
  whiten   "within-person whitening": learn which directions vary for the SAME
           person in our cameras (pose, lighting, camera) and shrink them
           (shrinkage alpha keeps it stable; a classical metric-learning step)
  linear   a residual linear layer y = x + xA + b, trained with batch-hard
           triplet loss on our people; starts as "no change" (A = 0, b = 0)
           and a weight-decay penalty keeps it close to that

The best candidate on VALIDATION (mAP, then d') is kept. --final-test then
scores it once on the TEST people and saves it as an .npz the app can load.

  torchenv python training/train_adapter.py --data datasets/reid/ug_plaza_v1
  torchenv python training/train_adapter.py --data datasets/reid/ug_plaza_v1 --final-test
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train_osnet import evaluate  # noqa: E402  (numpy-only)


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def apply(t, x):
    """Our layer: y = normalize((x - mean) @ M + bias)."""
    return normalize((x - t["mean"]) @ t["M"] + t["bias"])


def identity(dim):
    return {"mean": np.zeros(dim, np.float32), "M": np.eye(dim, dtype=np.float32), "bias": np.zeros(dim, np.float32)}


def score(t, f, split):
    """Flip-averaged, cross-camera Rank-1 / mAP / d' (the same code as every other score)."""
    def feats(part):
        v = apply(t, f[f"{split}_{part}_x"]) + apply(t, f[f"{split}_{part}_xf"])
        return normalize(v), f[f"{split}_{part}_id"], f[f"{split}_{part}_cam"]
    return evaluate(*feats("query"), *feats("gallery"))


def fit_center(x):
    t = identity(x.shape[1])
    t["mean"] = x.mean(axis=0).astype(np.float32)
    return t


def fit_whiten(x, ids, alpha):
    """Within-person covariance S; M = (S + alpha * avg_var * I)^(-1/2), scaled to unit average."""
    centred = x.copy()
    for person in np.unique(ids):
        rows = ids == person
        centred[rows] -= x[rows].mean(axis=0)
    s = centred.T @ centred / len(x)
    s += alpha * np.trace(s) / len(s) * np.eye(len(s))
    values, vectors = np.linalg.eigh(s)
    m = vectors @ np.diag(values ** -0.5) @ vectors.T
    t = fit_center(x)
    t["M"] = (m / np.mean(np.diag(m))).astype(np.float32)
    return t


def fit_linear(x, ids, f, margin, decay, epochs, seed, log):
    """Residual linear layer trained with batch-hard triplet loss; best epoch on validation."""
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dim = x.shape[1]
    a = torch.zeros(dim, dim, requires_grad=True)
    b = torch.zeros(dim, requires_grad=True)
    optimizer = torch.optim.Adam([a, b], lr=1e-3, weight_decay=0.0)
    xt, people = torch.tensor(x), np.unique(ids)
    by_person = {p: np.flatnonzero(ids == p) for p in people}
    p_count, k_count = 32, 8

    def current():
        t = identity(dim)
        t["M"] = (np.eye(dim) + a.detach().numpy()).astype(np.float32)
        t["bias"] = b.detach().numpy().astype(np.float32)
        return t

    best_t, best = identity(dim), score(identity(dim), f, "val")
    best_epoch = 0
    for epoch in range(1, epochs + 1):
        for _ in range(len(x) // (p_count * k_count)):
            chosen = rng.choice(people, p_count, replace=False)
            rows = np.concatenate([rng.choice(by_person[p], k_count, replace=len(by_person[p]) < k_count)
                                   for p in chosen])
            labels = torch.tensor(np.repeat(np.arange(p_count), k_count))
            y = torch.nn.functional.normalize(xt[rows] + xt[rows] @ a + b, dim=1)
            d = 1 - y @ y.T
            same = labels[:, None] == labels[None, :]
            hardest_positive = (d * same).max(dim=1).values
            hardest_negative = (d + same * 4.0).min(dim=1).values
            loss = torch.relu(hardest_positive - hardest_negative + margin).mean() + decay * (a ** 2).sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        val = score(current(), f, "val")
        better = (val["mAP"], val["dprime"]) > (best["mAP"], best["dprime"])
        if better:
            best_t, best, best_epoch = current(), val, epoch
        log.append({"epoch": epoch, "loss": round(float(loss.detach()), 4), **{k: val[k] for k in ("rank1", "mAP", "dprime")}})
    return best_t, best, best_epoch


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", default="person_reid_retail_0277")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--final-test", action="store_true")
    args = parser.parse_args()

    data = Path(args.data)
    f = dict(np.load(data / f"features_{args.model}.npz"))
    x = np.concatenate([f["train_x"], f["train_xf"]])          # mirror images = free extra examples
    ids = np.concatenate([f["train_id"], f["train_id"]])
    dim = x.shape[1]
    print(f"training people: {len(np.unique(ids))}, vectors: {len(x)} (dimension {dim})")

    candidates = {"none": identity(dim), "center": fit_center(x)}
    for alpha in (0.3, 1.0, 3.0):
        candidates[f"whiten a={alpha}"] = fit_whiten(x, ids, alpha)
    curves = {}
    for margin, decay in ((0.1, 1e-3), (0.2, 1e-3), (0.1, 1e-2)):
        started, log = time.time(), []
        t, val, epoch = fit_linear(x, ids, f, margin, decay, args.epochs, args.seed, log)
        name = f"linear m={margin} wd={decay}"
        candidates[name] = t
        curves[name] = {"best_epoch": epoch, "seconds": round(time.time() - started, 1), "history": log}

    rows = []
    for name, t in candidates.items():
        val = score(t, f, "val")
        rows.append((name, val))
        extra = f"   (best epoch {curves[name]['best_epoch']})" if name in curves else ""
        print(f"  {name:24s} val Rank-1 {val['rank1']:.3f}  mAP {val['mAP']:.3f}  d' {val['dprime']:.2f}{extra}")
    name, val = max(rows, key=lambda r: (r[1]["mAP"], r[1]["dprime"]))
    print(f"chosen on validation: {name}")

    summary = {"model": args.model, "chosen": name, "validation": {n: v for n, v in rows}, "curves": curves,
               "candidates_tried": len(rows)}
    if args.final_test:
        summary["test"] = {n: score(candidates[n], f, "test") for n in dict.fromkeys(["none", name])}
        for n, r in summary["test"].items():
            print(f"TEST (scored once) {n:24s} Rank-1 {r['rank1']:.3f}  mAP {r['mAP']:.3f}  d' {r['dprime']:.2f}")
        t = candidates[name]
        target = data / f"adapter_{args.model}.npz"
        np.savez(target, mean=t["mean"], M=t["M"], bias=t["bias"], name=name)
        print(f"saved {target}")
    (data / f"adapter_{args.model}.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
