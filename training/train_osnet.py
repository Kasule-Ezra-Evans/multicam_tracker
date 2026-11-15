#!/usr/bin/env python3
"""Fine-tune OSNet Re-ID on OUR labelled dataset (run on a GPU: Colab / Kaggle).

What it does, in order:
  1. Reads the dataset exported by the app's "Label people" page
     (train/, val/query, val/gallery, test/query, test/gallery).
  2. Starts from the public MSMT17 weights (--init) instead of from scratch:
     the model already knows people in general; we teach it OUR cameras.
  3. First --freeze-epochs epochs: only the new per-person layer learns
     (its random start would otherwise disturb the pretrained model).
     Each epoch: batches of P people x K pictures; loss = label-smoothed
     cross-entropy (which person is this?) + batch-hard triplet loss (pictures
     of the same person closer than pictures of anyone else, by a margin).
  4. After each epoch: scores the VALIDATION people (Rank-1, mAP, d-prime;
     cross-camera only). Keeps the best epoch.
  5. Saves a checkpoint after EVERY epoch (model, optimizer, schedule, epoch,
     best score, random state) to --out (put it on Google Drive). If the
     session dies, run the same command again: it resumes automatically.
     With --checkpoint-every N it also saves every N batches inside an epoch
     (for slow CPU runs: a disconnect then loses minutes, not a whole epoch).
  6. Only with --final-test: scores the TEST people once with the best epoch,
     and exports the best model to ONNX for the app.

Epoch 0 (before any training) is also scored, so the log shows exactly what
the training added.

Values you may change (and should explain): --lr, --epochs, --p/--k,
--margin, --label-smoothing, --erasing. Defaults are standard for OSNet
fine-tuning.

Usage (Colab):
  python training/train_osnet.py --data /content/data/ug_plaza_v1 \
      --init /content/drive/MyDrive/reid/osnet_ain_x1_0_msmt17.pth \
      --out /content/drive/MyDrive/reid/runs/ain_ft_v1
  ... later, once happy with validation:
  python training/train_osnet.py ... --final-test
"""

import argparse
import csv
import json
import math
import os
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "osnet"))
sys.path.insert(0, str(HERE))

NAME = re.compile(r"^(\d+)_c(\d+)s\d+_(\d+)_(\d+)\.jpg$")


def read_split(folder):
    """[(path, person, camera)] from Market-style file names."""
    items = []
    for path in sorted(Path(folder).glob("*.jpg")):
        match = NAME.match(path.name)
        if match:
            items.append((str(path), int(match.group(1)), int(match.group(2))))
    return items


def evaluate(query_feats, query_ids, query_cams, gallery_feats, gallery_ids, gallery_cams):
    """Cross-camera Rank-1 / mAP (Market protocol) and d-prime. Inputs are numpy arrays."""
    import numpy as np
    dist = 1.0 - query_feats @ gallery_feats.T
    rank1, aps, same, different = [], [], [], []
    for i in range(len(query_ids)):
        keep = ~((gallery_ids == query_ids[i]) & (gallery_cams == query_cams[i]))  # ignore same camera
        d, ids = dist[i][keep], gallery_ids[keep]
        if not np.any(ids == query_ids[i]):
            continue
        order = np.argsort(d)
        hits = (ids[order] == query_ids[i]).astype(float)
        rank1.append(hits[0])
        precision = np.cumsum(hits) / (np.arange(len(hits)) + 1)
        aps.append(float((precision * hits).sum() / hits.sum()))
        same += d[ids == query_ids[i]].tolist()
        different += d[ids != query_ids[i]].tolist()
    if not rank1:
        return {"rank1": None, "mAP": None, "dprime": None, "queries": 0}
    same, different = np.array(same), np.array(different)
    dprime = (different.mean() - same.mean()) / math.sqrt(0.5 * (different.var() + same.var()) + 1e-12)
    return {"rank1": round(float(np.mean(rank1)), 4), "mAP": round(float(np.mean(aps)), 4),
            "dprime": round(float(dprime), 3), "queries": len(rank1),
            "same_median": round(float(np.median(same)), 4), "different_p01": round(float(np.quantile(different, 0.01)), 4)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="exported dataset folder")
    parser.add_argument("--init", required=True, help="starting weights (.pth), e.g. osnet_ain_x1_0 MSMT17")
    parser.add_argument("--arch", default="osnet_ain_x1_0")
    parser.add_argument("--out", required=True, help="checkpoint folder (on Google Drive)")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--warmup", type=int, default=3, help="epochs of linear learning-rate warm-up")
    parser.add_argument("--freeze-epochs", type=int, default=2,
                        help="first epochs train only the new per-person layer (protects the pretrained model)")
    parser.add_argument("--trainable", default="all",
                        help="blocks that learn after the frozen epochs: 'all', or e.g. 'conv4,conv5' "
                             "(partial fine-tuning: faster, less overfitting with few people)")
    parser.add_argument("--val-flip", type=int, default=1,
                        help="1 = average each picture with its mirror image when scoring validation (slower)")
    parser.add_argument("--p", type=int, default=16, help="people per batch")
    parser.add_argument("--k", type=int, default=4, help="pictures per person per batch")
    parser.add_argument("--distill", type=float, default=0.0,
                        help="weight of the 'do not forget' loss: keep features close to the starting model's "
                             "(cosine distance to a frozen copy); 0 = off")
    parser.add_argument("--margin", type=float, default=0.3, help="triplet margin")
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--erasing", type=float, default=0.5, help="random-erasing probability")
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--max-batches", type=int, default=0, help="smoke test: stop each epoch early")
    parser.add_argument("--own-share", type=float, default=0.0,
                        help="share of each batch's people taken from OUR footage (person numbers below 10000); "
                             "0 = no balancing. 0.5 = half ours, half public crowds")
    parser.add_argument("--checkpoint-every", type=int, default=0,
                        help="also save every N batches inside an epoch (CPU runs); 0 = only after each epoch")
    parser.add_argument("--progress-every", type=int, default=50, help="print a progress line every N batches")
    parser.add_argument("--simulate-disconnect", type=int, default=0,
                        help="test only: die abruptly after N batches of this run (checks resuming)")
    parser.add_argument("--final-test", action="store_true", help="score the TEST set once and export ONNX")
    args = parser.parse_args()

    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset, Sampler
    from torchvision import transforms as T
    from export_osnet import build, load_weights

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else
                                 f"  (no GPU: slow, {torch.get_num_threads()} CPU threads)"))

    data = Path(args.data)
    train = read_split(data / "train")
    people = sorted({p for _, p, _ in train})
    label_of = {p: i for i, p in enumerate(people)}
    print(f"training: {len(people)} people, {len(train)} pictures")
    if len(people) < 2:
        raise SystemExit("Need at least 2 training people.")
    splits = {s: (read_split(data / s / "query"), read_split(data / s / "gallery")) for s in ("val", "test")}

    normalize = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    train_tf = T.Compose([T.Resize((args.height, args.width)), T.RandomHorizontalFlip(),
                          T.Pad(10), T.RandomCrop((args.height, args.width)),
                          T.ColorJitter(0.2, 0.15, 0.15, 0.0), T.ToTensor(), normalize,
                          T.RandomErasing(p=args.erasing, value="random")])
    test_tf = T.Compose([T.Resize((args.height, args.width)), T.ToTensor(), normalize])

    class Pictures(Dataset):
        def __init__(self, items, transform):
            self.items, self.transform = items, transform

        def __len__(self):
            return len(self.items)

        def __getitem__(self, i):
            path, person, cam = self.items[i]
            return self.transform(Image.open(path).convert("RGB")), label_of.get(person, -1), cam

    class PK(Sampler):
        """P people x K pictures per batch (triplet loss needs several per person)."""

        def __init__(self, items, p, k, seed, own_share=0.0):
            self.by_person = defaultdict(list)
            for i, (_, person, _) in enumerate(items):
                self.by_person[person].append(i)
            self.own = [q for q in self.by_person if q < 10000]       # our footage (plaza)
            self.public = [q for q in self.by_person if q >= 10000]   # WILDTRACK / MOT20
            self.own_count = (round(p * own_share) if own_share > 0 and self.own and self.public else 0)
            self.p, self.k, self.rng = p, k, random.Random(seed)
            self.length = (len(items) // (p * k)) * p * k
            self.skip = 0          # batches of this epoch already trained (resume inside an epoch)

        def __iter__(self):
            persons = list(self.by_person)
            batches = []
            for _ in range(max(1, self.length // (self.p * self.k))):
                if self.own_count:
                    chosen = (self.rng.sample(self.own, min(self.own_count, len(self.own)))
                              + self.rng.sample(self.public, min(self.p - self.own_count, len(self.public))))
                else:
                    chosen = self.rng.sample(persons, min(self.p, len(persons)))
                batch = []
                for person in chosen:
                    pool = self.by_person[person]
                    batch += (self.rng.sample(pool, self.k) if len(pool) >= self.k
                              else [self.rng.choice(pool) for _ in range(self.k)])
                batches.append(batch)
            skip, self.skip = self.skip, 0
            return iter([i for b in batches[skip:] for i in b])

        def __len__(self):
            return max(1, self.length)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    model = build(args.arch, loss="triplet")  # training mode returns (person scores, features)
    load_weights(model, args.init)
    teacher = None
    if args.distill > 0:  # a frozen copy of the starting model, to measure forgetting against
        import copy
        teacher = copy.deepcopy(model).to(device).eval()
        for parameter in teacher.parameters():
            parameter.requires_grad = False
    model.classifier = torch.nn.Linear(model.classifier.in_features, len(people))
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, amsgrad=True)

    def lr_at(epoch):  # warm-up, then cosine decay
        if epoch < args.warmup:
            return args.lr * (epoch + 1) / args.warmup
        progress = (epoch - args.warmup) / max(1, args.epochs - args.warmup)
        return args.lr * 0.5 * (1 + math.cos(math.pi * progress))

    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    start_epoch, best, history = 1, {"mAP": -1.0, "epoch": 0}, []
    last = out / "last.pth"
    if last.exists():  # resume after a disconnect
        state = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if state.get("scaler") and scaler.is_enabled():
            scaler.load_state_dict(state["scaler"])
        start_epoch, best, history = state["epoch"] + 1, state["best"], state["history"]
        random.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_rng"].cpu())  # saved on the GPU device by map_location
        print(f"resumed after epoch {state['epoch']} (best so far: epoch {best['epoch']}, mAP {best['mAP']})")
    partial, resume = out / "partial.pth", None
    if partial.exists():
        state = torch.load(partial, map_location=device, weights_only=False)
        if state["epoch"] == start_epoch:     # saved inside the epoch that comes next
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            if state.get("scaler") and scaler.is_enabled():
                scaler.load_state_dict(state["scaler"])
            best, history = state["best"], state["history"]
            random.setstate(state["python_rng"])
            torch.set_rng_state(state["torch_rng"].cpu())
            resume = state
            print(f"resumed inside epoch {state['epoch']}: {state['batches']} batches were already done")
        else:
            partial.unlink()                  # older than the last finished epoch

    def features(items):
        loader = DataLoader(Pictures(items, test_tf), batch_size=128, num_workers=args.workers)
        model.eval()
        feats, ids, cams = [], [], []
        with torch.no_grad():
            for images, _, cam in loader:
                images = images.to(device)
                f = model(images)
                if args.val_flip or args.final_test:
                    f = f + model(torch.flip(images, dims=[3]))  # flip-averaged
                feats.append(F.normalize(f, dim=1).cpu())
                cams.append(cam)
        ids = [p for _, p, _ in items]
        return torch.cat(feats).numpy(), np.array(ids), torch.cat(cams).numpy()

    def score(split):
        query, gallery = splits[split]
        if not query or not gallery:
            return {"rank1": None, "mAP": None, "dprime": None, "queries": 0}
        return evaluate(*features(query), *features(gallery))

    def save(path, epoch):
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch, "best": best, "history": history, "args": vars(args),
                    "python_rng": random.getstate(), "torch_rng": torch.get_rng_state(), "people": people},
                   path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)

    def save_partial(epoch, batches, total, sampler_rng):
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch, "batches": batches, "total": total, "sampler_rng": sampler_rng,
                    "best": best, "history": history, "python_rng": random.getstate(),
                    "torch_rng": torch.get_rng_state()}, partial.with_suffix(".tmp"))
        partial.with_suffix(".tmp").replace(partial)

    if start_epoch == 1 and not history:
        before = score("val")
        history.append({"epoch": 0, "loss": None, "lr": 0, **{f"val_{k}": v for k, v in before.items()}})
        print(f"epoch 0 (before training): val {before}")
        # The starting model is a candidate too: training can only replace it by doing better.
        best = {"mAP": before["mAP"] if before["mAP"] is not None else -1.0, "epoch": 0,
                "rank1": before["rank1"], "dprime": before["dprime"]}
        save(out / "best.pth", 0)

    sampler = PK(train, args.p, args.k, args.seed, args.own_share)
    if sampler.own_count:
        print(f"balanced batches: {sampler.own_count} of {args.p} people from our footage "
              f"({len(sampler.own)} people), the rest from public crowds ({len(sampler.public)} people)")
    per_epoch = max(1, sampler.length // (args.p * args.k))
    loader = DataLoader(Pictures(train, train_tf), batch_size=args.p * args.k,
                        sampler=sampler, num_workers=args.workers, drop_last=True)
    done_here = 0
    for epoch in range(start_epoch, args.epochs + 1):
        for group in optimizer.param_groups:
            group["lr"] = lr_at(epoch - 1)
        frozen = epoch <= args.freeze_epochs
        learn = ("classifier",) if frozen else (None if args.trainable == "all" else
                                                tuple(args.trainable.split(",")) + ("fc", "classifier"))
        for name, parameter in model.named_parameters():
            parameter.requires_grad = learn is None or name.startswith(learn)
        model.train()
        started, total, batches = time.time(), 0.0, 0
        sampler_rng = sampler.rng.getstate()          # this epoch's batch order, for a resume inside it
        if resume is not None and resume["epoch"] == epoch:
            sampler.rng.setstate(resume["sampler_rng"])
            sampler_rng, sampler.skip = resume["sampler_rng"], resume["batches"]
            total, batches = resume["total"], resume["batches"]
            resume = None
        first, tick = batches, time.time()
        for images, labels, _ in loader:
            images, labels = images.to(device), labels.to(device)
            with torch.autocast(device_type="cuda", enabled=device == "cuda"):
                logits, feats = model(images)
                ce = F.cross_entropy(logits, labels, label_smoothing=args.label_smoothing)
                feats = F.normalize(feats.float(), dim=1)
                dist = 1.0 - feats @ feats.t()
                same = labels[:, None] == labels[None, :]
                hardest_positive = (dist * same.float()).max(dim=1).values          # furthest picture of the same person
                hardest_negative = (dist + same.float() * 4.0).min(dim=1).values    # closest picture of anyone else
                triplet = F.relu(hardest_positive - hardest_negative + args.margin).mean()
                loss = ce + triplet
                if teacher is not None and not frozen:   # frozen epochs: the backbone cannot drift
                    with torch.no_grad():
                        before = F.normalize(teacher(images).float(), dim=1)
                    loss = loss + args.distill * (1.0 - (feats * before).sum(dim=1)).mean()
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += loss.item()
            batches += 1
            if args.progress_every and batches % args.progress_every == 0:
                each = (time.time() - tick) / max(1, batches - first)
                print(f"  epoch {epoch}: batch {batches}/{per_epoch}, {each:.1f} s per batch, "
                      f"about {each * (per_epoch - batches) / 60:.0f} min left in this epoch", flush=True)
            if args.checkpoint_every and batches % args.checkpoint_every == 0 and batches < per_epoch:
                save_partial(epoch, batches, total, sampler_rng)
            done_here += 1
            if args.simulate_disconnect and done_here >= args.simulate_disconnect:
                print("simulated disconnect", flush=True)
                os._exit(1)
            if args.max_batches and batches >= args.max_batches:
                break
        val = score("val")
        row = {"epoch": epoch, "loss": round(total / max(1, batches), 4), "lr": round(lr_at(epoch - 1), 7),
               "seconds": round(time.time() - started, 1), "frozen": frozen,
               **{f"val_{k}": v for k, v in val.items()}}
        history.append(row)
        improved = val["mAP"] is not None and val["mAP"] > best["mAP"]
        if improved:
            best = {"mAP": val["mAP"], "epoch": epoch, "rank1": val["rank1"], "dprime": val["dprime"]}
            save(out / "best.pth", epoch)
        save(last, epoch)
        if partial.exists():
            partial.unlink()
        with open(out / "history.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(history[-1].keys()))
            writer.writeheader()
            writer.writerows(r for r in history if set(r) <= set(history[-1]))
        print(f"epoch {epoch}/{args.epochs}{' (only new layer)' if frozen else ''}  loss {row['loss']}  val Rank-1 {val['rank1']}  mAP {val['mAP']}  "
              f"d' {val['dprime']}  {'(best so far)' if improved else ''}  [{row['seconds']} s]", flush=True)

    summary = {"best_epoch": best, "history": history}
    if args.final_test:
        state = torch.load(out / "best.pth", map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        summary["test"] = score("test")
        (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")  # keep the score even if export fails
        print(f"TEST (scored once, best epoch {best['epoch']}): {summary['test']}")
        model.eval().cpu()
        model.classifier = torch.nn.Identity()
        dummy = torch.randn(2, 3, args.height, args.width)
        torch.onnx.export(model, dummy, str(out / "osnet_ours.onnx"), input_names=["images"],
                          output_names=["features"], dynamic_axes={"images": {0: "batch"}, "features": {0: "batch"}},
                          opset_version=17, dynamo=False)
        print(f"exported {out / 'osnet_ours.onnx'}: copy it to the laptop and add it with manage_models.py")
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
