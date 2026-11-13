#!/usr/bin/env python3
"""Cache a Re-ID model's features for every picture of an exported dataset.

The first step of training our own layer on top of a model we cannot retrain
(Intel 0277 is published for inference only): run the frozen model once over
every picture (and its mirror image), save the vectors, then train the layer on
the saved vectors in seconds (training/train_adapter.py).

  python training/extract_features.py --data datasets/reid/ug_plaza_v1 --model person_reid_retail_0277

Writes <data>/features_<model>.npz with, per split (train, val_query,
val_gallery, test_query, test_gallery): <split>_x (pictures), <split>_xf
(mirror images), <split>_id (person), <split>_cam (camera), <split>_frame.
"""

import argparse
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from multicam.registry import load_registry, weights_path  # noqa: E402
from multicam.reid import OsnetOnnxReID  # noqa: E402

NAME = re.compile(r"^(\d+)_c(\d+)s\d+_(\d+)_(\d+)\.jpg$")
SPLITS = {"train": "train", "val_query": "val/query", "val_gallery": "val/gallery",
          "test_query": "test/query", "test_gallery": "test/gallery"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", default="person_reid_retail_0277")
    parser.add_argument("--device", default="gpu")
    args = parser.parse_args()

    data = Path(args.data)
    entry = load_registry()["models"][args.model]
    model = OsnetOnnxReID(weights_path(entry), device=args.device,
                          input_format=entry.get("input_format", "imagenet_rgb"))
    print(f"{args.model} on {model.device}", flush=True)
    out = {}
    for split, folder in SPLITS.items():
        paths = [p for p in sorted((data / folder).glob("*.jpg")) if NAME.match(p.name)]
        started, x, xf = time.time(), [], []
        for start in range(0, len(paths), 64):
            images = [cv2.imread(str(p)) for p in paths[start:start + 64]]
            x.append(model.embed(images))
            xf.append(model.embed([cv2.flip(image, 1) for image in images]))
        meta = np.array([[int(g) for g in NAME.match(p.name).group(1, 2, 3)] for p in paths])
        out[f"{split}_x"], out[f"{split}_xf"] = np.concatenate(x), np.concatenate(xf)
        out[f"{split}_id"], out[f"{split}_cam"], out[f"{split}_frame"] = meta[:, 0], meta[:, 1], meta[:, 2]
        print(f"  {split}: {len(paths)} pictures, {time.time() - started:.0f} s", flush=True)
    target = data / f"features_{args.model}.npz"
    np.savez_compressed(target, **out)
    print(f"saved {target}")


if __name__ == "__main__":
    main()
