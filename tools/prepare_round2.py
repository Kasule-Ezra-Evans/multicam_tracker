#!/usr/bin/env python3
"""Everything between "labelling finished" and "upload to Colab", in one go.

Training round 2 asks three questions with the SAME validation and test people:
  1. does labelling more minutes help?      h8 (8 human training minutes) vs h15 (15)
  2. can automatic labels replace a human?  auto (8 human + 7 automatic minutes) vs h15
  3. does "do not forget" help?             h15 with --distill vs h15

Steps:
  1. export ug_plaza_v2        every finished window (15 training minutes)
  2. export ug_plaza_v2_h8     only training windows train01-08; val/test identical
  3. Intel 0277 features of ug_plaza_v2_h8 (for the automatic labels' safety checks)
  4. ug_plaza_v2_auto          ug_plaza_v2_h8 + automatic people from the 7 extra minutes
  5. one zip for Google Drive: datasets/colab_round2.zip

  python tools/prepare_round2.py            (refuses while lookalike questions are left)
  python tools/prepare_round2.py --force    (dry run on the answers so far)
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import multicam.labeling as labeling  # noqa: E402
from multicam.registry import load_registry  # noqa: E402

MODEL = "person_reid_retail_0277"
HUMAN8 = [f"train{i:02d}" for i in range(1, 9)]


def run(*command):
    print("\n$", " ".join(command), flush=True)
    subprocess.run([sys.executable, *command], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", default="ug_plaza_v1", help="the labelling dataset")
    parser.add_argument("--auto", default="ug_plaza_auto", help="the unlabelled minutes for automatic labels")
    parser.add_argument("--prefix", default="ug_plaza_v2")
    parser.add_argument("--force", action="store_true", help="export even if questions are left")
    args = parser.parse_args()

    entry = load_registry()["models"][MODEL]
    ds = labeling.get_dataset(args.labels, embedder=None, model_name=MODEL, thresholds=entry.get("thresholds"))
    unfinished = [w["window"] for w in ds.windows() if w["status"] != "done"]
    left = ds.lookalikes(limit=1)["remaining"]
    print(f"windows not done: {unfinished or 'none'}; lookalike questions left: {left}")
    if (unfinished or left) and not args.force:
        sys.exit("Labelling is not finished yet: finish it on the Label people page, or use --force for a dry run.")

    full, h8, auto = args.prefix, f"{args.prefix}_h8", f"{args.prefix}_auto"
    for name, windows in ((full, None), (h8, HUMAN8)):
        summary = ds.export(name, train_windows=windows)
        print(f"exported {name}: " + ", ".join(f"{b} {s['people']} people / {s['pictures']} pictures"
                                                 for b, s in summary["splits"].items())
              + f"; dropped as leaks {len(summary['dropped_as_leaks'])}")
    run("training/extract_features.py", "--data", f"datasets/reid/{h8}", "--model", MODEL)
    run("tools/make_pseudo_dataset.py", "--auto", args.auto, "--base", h8, "--out", auto)
    run("tools/pack_for_colab.py", "--dataset", ",".join((full, h8, auto)), "--name", "round2")

    sizes = {}
    for name in (full, h8, auto):
        summary = json.loads((ROOT / "datasets" / "reid" / name / "dataset.json").read_text(encoding="utf-8"))
        train = sum(1 for _ in (ROOT / "datasets" / "reid" / name / "train").glob("*.jpg"))
        people = len({p.name.split("_")[0] for p in (ROOT / "datasets" / "reid" / name / "train").glob("*.jpg")})
        sizes[name] = {"train_people": people, "train_pictures": train, "val": summary["splits"]["val"],
                       "test": summary["splits"]["test"]}
    print("\n" + json.dumps(sizes, indent=1))
    same = all(sizes[n]["val"] == sizes[full]["val"] and sizes[n]["test"] == sizes[full]["test"] for n in sizes)
    print("validation and test identical in all three:", same)
    print("\nNext: upload datasets/colab_round2.zip to Google Drive, folder MyDrive/reid/, "
          "then run training/colab_round2.ipynb in Colab.")


if __name__ == "__main__":
    main()
