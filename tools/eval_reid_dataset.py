#!/usr/bin/env python3
"""Score Re-ID models on OUR exported dataset (the fair before/after comparison).

Uses the same metric code as training/train_osnet.py (cross-camera Rank-1,
mAP and d-prime, Market protocol: same-camera matches are ignored), so the
off-the-shelf models and our fine-tuned model are compared on exactly the same
people and pictures.

  python tools/eval_reid_dataset.py --data datasets/reid/ug_plaza_v1 --split val
  python tools/eval_reid_dataset.py --data datasets/reid/ug_plaza_v1 --split test --models person_reid_retail_0277,osnet_ours

Use --split val while developing. Use --split test only for the final report,
and only once per model.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "training"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from multicam.registry import load_registry, weights_path  # noqa: E402
from multicam.reid import OsnetOnnxReID, build_reid  # noqa: E402
from train_osnet import evaluate, read_split  # noqa: E402  (numpy-only parts)


def features(model, items):
    if hasattr(model, "members"):     # ensemble: each member flip-averaged on its own, then joined (exact weights)
        parts = [features(m, items) for m in model.members]
        joined = np.hstack([v * s for (v, _, _), s in zip(parts, model.scales)]).astype(np.float32)
        return joined, parts[0][1], parts[0][2]
    vectors = []
    for start in range(0, len(items), 64):
        images = [cv2.imread(path) for path, _, _ in items[start:start + 64]]
        flipped = [cv2.flip(image, 1) for image in images]
        v = model.embed(images) + model.embed(flipped)  # flip-averaged, like training
        vectors.append(v / np.linalg.norm(v, axis=1, keepdims=True))
    return (np.concatenate(vectors), np.array([p for _, p, _ in items]), np.array([c for _, _, c in items]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--models", default="person_reid_retail_0277,osnet_ain_x1_0_msmt17")
    parser.add_argument("--device", default="gpu")
    args = parser.parse_args()

    data = Path(args.data)
    query, gallery = read_split(data / args.split / "query"), read_split(data / args.split / "gallery")
    print(f"{args.split}: {len(query)} query and {len(gallery)} gallery pictures "
          f"({len({p for _, p, _ in query + gallery})} people)")
    registry = load_registry()
    results = {}
    for name in [m.strip() for m in args.models.split(",") if m.strip()]:
        entry = registry["models"].get(name)
        if entry is None:
            print(f"  {name}: not in the registry")
            continue
        if entry.get("backend") == "ensemble":
            model = build_reid(entry, {"device": args.device})
        else:
            model = OsnetOnnxReID(weights_path(entry), device=args.device,
                                  precision=entry.get("gpu_precision", "f16"),
                                  input_format=entry.get("input_format", "imagenet_rgb"))
        results[name] = evaluate(*features(model, query), *features(model, gallery))
        r = results[name]
        print(f"  {name:28s} Rank-1 {r['rank1']}  mAP {r['mAP']}  d' {r['dprime']}  ({r['queries']} queries)")
    out = data / f"scores_{args.split}.json"
    previous = json.loads(out.read_text()) if out.exists() else {}
    previous.update(results)
    out.write_text(json.dumps(previous, indent=1), encoding="utf-8")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
