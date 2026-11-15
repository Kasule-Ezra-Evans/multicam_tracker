#!/usr/bin/env python3
"""One upload for training round 3 on Kaggle (a second free GPU when Colab's limit is reached).

  python tools/pack_for_kaggle.py --wildtrack-part C:/Users/who/Downloads/round3_wildtrack.zip

Contents (Kaggle may unzip it on upload; the notebook handles both):
  KAGGLE_ROUND3.txt              marker the notebook looks for
  training/                      train_osnet.py, osnet/, prepare_public_crowds.py
  data/ug_plaza_v2/              our plaza dataset, exactly the copy round 2 trained on
  data/parts/wildtrack/          the finished WILDTRACK part (train + crowded exam + DONE)
MOT20 is not included: the notebook downloads it on Kaggle (fast there) and converts it the same way.
Our new-site footage is never included (test only).
"""

import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ["training/train_osnet.py", "training/export_osnet.py", "training/osnet/osnet.py", "training/osnet/osnet_ain.py",
        "training/prepare_public_crowds.py"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--wildtrack-part", required=True, help="round3_wildtrack.zip saved by the Colab notebook")
    parser.add_argument("--plaza-from", default=str(ROOT / "datasets" / "colab_round2.zip"))
    parser.add_argument("--out", default=str(ROOT / "datasets" / "kaggle_round3.zip"))
    args = parser.parse_args()
    out = Path(args.out)
    counts = {}
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:     # pictures are already compressed
        z.writestr("KAGGLE_ROUND3.txt", "training round 3 package\n")
        for name in CODE:
            z.write(ROOT / name, name)
        with zipfile.ZipFile(args.plaza_from) as plaza:
            for info in plaza.infolist():
                if info.filename.startswith("data/ug_plaza_v2/") and not info.is_dir():
                    z.writestr(info.filename, plaza.read(info))
                    counts["plaza"] = counts.get("plaza", 0) + 1
        with zipfile.ZipFile(args.wildtrack_part) as part:
            names = part.namelist()
            if "DONE" not in names:
                raise SystemExit("the WILDTRACK part has no DONE marker: it did not finish")
            for info in part.infolist():
                if not info.is_dir():
                    z.writestr("data/parts/wildtrack/" + info.filename, part.read(info))
                    counts["wildtrack"] = counts.get("wildtrack", 0) + 1
    print(f"{out}: {counts}, {out.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
