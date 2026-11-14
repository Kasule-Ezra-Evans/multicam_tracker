#!/usr/bin/env python3
"""Bundle the exported dataset + training code into ONE zip for Google Drive.

  python tools/pack_for_colab.py --dataset ug_plaza_v1
  -> datasets/colab_ug_plaza_v1.zip   (upload it to MyDrive/reid/ on Google Drive)

  python tools/pack_for_colab.py --dataset ug_plaza_v2,ug_plaza_v2_h8,ug_plaza_v2_auto --name round2
  -> datasets/colab_round2.zip        (several datasets in one zip)

Contains only cropped person pictures (no videos), the training scripts and
the Colab notebook. Treat the zip as personal data: keep it in your own Drive
and delete it there when training is finished.
"""

import argparse
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, help="name(s) under datasets/reid/, comma-separated")
    parser.add_argument("--name", help="zip name (default: the dataset name)")
    args = parser.parse_args()
    names = [n.strip() for n in args.dataset.split(",") if n.strip()]
    for name in names:
        if not (ROOT / "datasets" / "reid" / name / "dataset.json").exists():
            sys.exit(f"datasets/reid/{name} not found: export it first from the Label people page.")
    out = ROOT / "datasets" / f"colab_{args.name or names[0]}.zip"
    count = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as archive:  # JPEGs are already compressed
        for name in names:
            data = ROOT / "datasets" / "reid" / name
            for path in sorted(data.rglob("*")):
                if path.is_file() and not path.name.startswith(("features_", "adapter_", "scores_")):
                    archive.write(path, Path("data") / name / path.relative_to(data))
                    count += 1
        for path in sorted((ROOT / "training").rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                archive.write(path, Path("training") / path.relative_to(ROOT / "training"))
    print(f"{out}  ({count} dataset files, {out.stat().st_size / 1e6:.1f} MB)")
    print("Upload it to Google Drive: MyDrive/reid/  then open training/colab_train.ipynb in Colab.")


if __name__ == "__main__":
    main()
