#!/usr/bin/env python3
"""Training round 3 data: our plaza labels + public CROWDED datasets (runs on Colab).

  WILDTRACK  (EPFL, CVPR 2018) 7 overlapping HD cameras over a public square,
             dense unscripted crowds, 400 annotated frames per camera.
             Research use; cite Chavdarova et al. 2018. No licence text on the
             download page.
  MOT20      (MOTChallenge) 4 very crowded training videos (train station,
             stadium exit, square at night). CC BY-NC-SA 3.0 (non-commercial,
             share-alike); cite Dendorfer et al. 2020.

Both are research / NON-COMMERCIAL: a model trained on them must not be used
commercially without the owners' permission.

Output (Market-1501 style, like our own exports):
  <out>/train/        plaza training people + WILDTRACK training people + MOT20 people
  <out>/val/, test/   copied from the plaza dataset (validation picks the epoch)
  <exam>/test/query, test/gallery
                      the CROWDED EXAM: WILDTRACK people whose ID ends in 0, 1 or 2
                      (about 30%). They are never in training (split by PERSON,
                      the standard re-identification protocol). Query = one
                      picture per person per camera; the rest is the gallery.

Person numbers: plaza as is (1-999), WILDTRACK 10000+ID, MOT20 20000 +
5000 x sequence + ID. Cameras: plaza 1-7, WILDTRACK 11-17, MOT20 21-24.

  python prepare_public_crowds.py --plaza data/ug_plaza_v2 --out data/ug_plaza_r3 --exam data/wildtrack_exam
  python prepare_public_crowds.py ... --dry-run      # counts only (labels must be readable)
"""

import argparse
import io
import json
import shutil
import subprocess
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

WILDTRACK_URL = "http://documents.epfl.ch/groups/c/cv/cvlab-unit/www/data/Wildtrack/Wildtrack_dataset_full.zip"
MOT20_URL = "https://motchallenge.net/data/MOT20.zip"
MOT20_SEQUENCES = ("MOT20-01", "MOT20-02", "MOT20-03", "MOT20-05")
EXAM_DIGITS = (0, 1, 2)          # WILDTRACK person IDs ending in these digits = the crowded exam


def download(url, dest):
    dest = Path(dest)
    if dest.exists() and zipfile.is_zipfile(dest):
        print(f"have {dest.name}")
        return dest
    print(f"downloading {url} ...", flush=True)
    subprocess.run(["wget", "-c", "-q", "--show-progress", "--progress=bar:force:noscroll", url, "-O", str(dest)],
                   check=True)
    return dest


def evenly(items, count):
    """Up to ``count`` items, evenly spread (keeps the first and last)."""
    if len(items) <= count:
        return list(items)
    picks = np.linspace(0, len(items) - 1, count).round().astype(int)
    return [items[i] for i in sorted(set(picks.tolist()))]


def crop(image, box, min_height):
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    h, w = image.shape[:2]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if y2 - y1 < min_height or x2 - x1 < min_height // 4:
        return None
    return image[y1:y2, x1:x2]


def real_files(names):
    """Zip entries that are real files: no folders, no macOS extras ("._name", __MACOSX, .DS_Store)."""
    out = []
    for n in names:
        base = n.rsplit("/", 1)[-1]
        if not base or base.startswith(".") or "__MACOSX" in n:
            continue
        out.append(n)
    return out


def wildtrack(zip_path, train_dir, exam_dir, per_view, min_height, dry_run):
    import cv2
    z = zipfile.ZipFile(zip_path)
    names = real_files(z.namelist())
    annotations = sorted(n for n in names if "annotations_positions/" in n and n.endswith(".json"))
    images = {}
    for n in names:
        parts = n.split("/")
        if (len(parts) >= 3 and parts[-2].startswith("C") and parts[-2][1:].isdigit()
                and Path(parts[-1]).stem.isdigit()):
            images[(int(parts[-2][1:]) - 1, int(Path(parts[-1]).stem))] = n   # (view 0-6, frame) -> file
    seen = defaultdict(list)          # (person, view) -> [(frame, box)]
    for i, n in enumerate(annotations):
        frame = int(Path(n).stem)
        people = json.loads(z.read(n))
        if i == 0:
            print("WILDTRACK annotation example:", json.dumps(people[0])[:300] if people else "(empty)")
        for person in people:
            pid = int(person["personID"])
            for view in person.get("views", []):
                box = (view["xmin"], view["ymin"], view["xmax"], view["ymax"])
                if min(box) < 0 or box[3] - box[1] < min_height:
                    continue                                  # not visible in this view, or too small
                seen[(pid, int(view["viewNum"]))].append((frame, box))
    people = sorted({pid for pid, _ in seen})
    exam_people = {p for p in people if p % 10 in EXAM_DIGITS}
    print(f"WILDTRACK: {len(annotations)} annotated frames, {len(images)} pictures, {len(people)} people "
          f"({len(exam_people)} held out for the crowded exam)")
    wanted = defaultdict(list)        # (view, frame) -> [(pid, box, role, k)]
    for (pid, view), visits in seen.items():
        visits = evenly(sorted(visits), per_view)
        exam = pid in exam_people
        middle = len(visits) // 2
        for k, (frame, box) in enumerate(visits):
            role = ("query" if k == middle else "gallery") if exam else "train"
            wanted[(view, frame)].append((pid, box, role, k))
    counts = defaultdict(int)
    if dry_run:
        for jobs in wanted.values():
            for _, _, role, _ in jobs:
                counts[role] += 1
        print("WILDTRACK pictures (dry run):", dict(counts))
        return dict(counts)
    for (view, frame), jobs in sorted(wanted.items()):
        if (view, frame) not in images:
            continue
        image = cv2.imdecode(np.frombuffer(z.read(images[(view, frame)]), np.uint8), cv2.IMREAD_COLOR)
        for pid, box, role, k in jobs:
            piece = crop(image, box, min_height)
            if piece is None:
                continue
            name = f"{10000 + pid}_c{11 + view}s1_{frame:06d}_{k:02d}.jpg"
            folder = Path(train_dir) if role == "train" else Path(exam_dir) / "test" / role
            folder.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(folder / name), piece, [cv2.IMWRITE_JPEG_QUALITY, 92])
            counts[role] += 1
    print("WILDTRACK pictures:", dict(counts))
    return dict(counts)


def mot20(zip_path, train_dir, per_person, min_height, min_visibility, dry_run, labels_zip=None):
    import cv2
    z = zipfile.ZipFile(zip_path) if zip_path else None
    labels = zipfile.ZipFile(labels_zip) if labels_zip else z
    names = real_files(labels.namelist())
    image_names = set(real_files(z.namelist())) if z is not None else set()
    counts = defaultdict(int)
    for s, seq in enumerate(MOT20_SEQUENCES):
        gt_name = next(n for n in names if n.endswith(f"{seq}/gt/gt.txt"))
        gt = np.loadtxt(io.BytesIO(labels.read(gt_name)), delimiter=",")
        # columns: frame, id, left, top, width, height, counts (1), class (1 = pedestrian), visibility
        keep = ((gt[:, 6] == 1) & (gt[:, 7] == 1) & (gt[:, 8] >= min_visibility)
                & (gt[:, 5] >= min_height) & (gt[:, 4] >= min_height / 4))
        rows = gt[keep]
        wanted = defaultdict(list)    # frame -> [(pid, box, k)]
        for pid in np.unique(rows[:, 1]).astype(int):
            mine = rows[rows[:, 1] == pid]
            mine = mine[np.argsort(mine[:, 0])]
            for k, r in enumerate(evenly(list(mine), per_person)):
                wanted[int(r[0])].append((pid, (r[2], r[3], r[2] + r[4], r[3] + r[5]), k))
        people = len(np.unique(rows[:, 1]))
        pictures = sum(len(v) for v in wanted.values())
        print(f"{seq}: {people} people, {pictures} pictures")
        counts["people"] += people
        if dry_run:
            counts["train"] += pictures
            continue
        prefix = gt_name[: -len("gt/gt.txt")]
        for frame, jobs in sorted(wanted.items()):
            name = f"{prefix}img1/{frame:06d}.jpg"
            if name not in image_names:
                name = next((n for n in image_names if n.endswith(f"{seq}/img1/{frame:06d}.jpg")), None)
                if name is None:
                    continue
            image = cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_COLOR)
            for pid, box, k in jobs:
                piece = crop(image, box, min_height)
                if piece is None:
                    continue
                out = Path(train_dir) / f"{20000 + 5000 * s + pid}_c{21 + s}s1_{frame:06d}_{k:02d}.jpg"
                cv2.imwrite(str(out), piece, [cv2.IMWRITE_JPEG_QUALITY, 92])
                counts["train"] += 1
    print("MOT20 pictures:", dict(counts))
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plaza", required=True, help="our exported dataset (train/, val/, test/)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--exam", required=True)
    parser.add_argument("--downloads", default="/content/public")
    parser.add_argument("--wildtrack-per-view", type=int, default=8, help="pictures per person per camera")
    parser.add_argument("--mot20-per-person", type=int, default=16)
    parser.add_argument("--min-height", type=int, default=64)
    parser.add_argument("--min-visibility", type=float, default=0.5)
    parser.add_argument("--mot20-labels", default=None, help="MOT20Labels.zip (dry run without the 5 GB zip)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    downloads = Path(args.downloads)
    downloads.mkdir(parents=True, exist_ok=True)
    out, exam = Path(args.out), Path(args.exam)
    if not args.dry_run:
        for folder in (out, exam):
            if folder.exists():
                shutil.rmtree(folder)
        shutil.copytree(args.plaza, out, ignore=shutil.ignore_patterns("features_*", "adapter_*", "scores_*"))
    train_dir = out / "train"
    plaza_pictures = len(list(train_dir.glob("*.jpg"))) if train_dir.exists() else 0

    summary = {"dataset": out.name, "plaza_train_pictures": plaza_pictures, "sources": {}}
    if args.mot20_labels and args.dry_run:
        summary["sources"]["MOT20"] = mot20(None, train_dir, args.mot20_per_person, args.min_height,
                                            args.min_visibility, True, labels_zip=args.mot20_labels)
    else:
        wt = download(WILDTRACK_URL, downloads / "Wildtrack_dataset_full.zip")
        summary["sources"]["WILDTRACK"] = wildtrack(wt, train_dir, exam, args.wildtrack_per_view,
                                                    args.min_height, args.dry_run)
        mt = download(MOT20_URL, downloads / "MOT20.zip")
        summary["sources"]["MOT20"] = mot20(mt, train_dir, args.mot20_per_person, args.min_height,
                                            args.min_visibility, args.dry_run)
    summary["licences"] = {
        "WILDTRACK": "research use; cite Chavdarova et al., CVPR 2018 (no licence text on the download page)",
        "MOT20": "CC BY-NC-SA 3.0 (non-commercial, share-alike); cite Dendorfer et al. 2020",
        "ug_plaza": "public plaza footage, labelled by us"}
    summary["exam"] = f"WILDTRACK people whose ID ends in {EXAM_DIGITS}: never in training"
    if not args.dry_run:
        old = json.loads((out / "dataset.json").read_text(encoding="utf-8"))
        old.update(summary)
        (out / "dataset.json").write_text(json.dumps(old, indent=1), encoding="utf-8")
        exam.mkdir(parents=True, exist_ok=True)
        (exam / "dataset.json").write_text(json.dumps({"dataset": exam.name, "source": "WILDTRACK held-out people",
                                                       "licence": summary["licences"]["WILDTRACK"]}, indent=1),
                                           encoding="utf-8")
        exam_pictures = len(list((exam / "test" / "query").glob("*.jpg")))
        wildtrack_train = summary["sources"].get("WILDTRACK", {}).get("train", 0)
        mot20_train = summary["sources"].get("MOT20", {}).get("train", 0)
        if not exam_pictures or not wildtrack_train or not mot20_train:
            raise SystemExit(f"preparation incomplete (exam {exam_pictures}, WILDTRACK {wildtrack_train}, "
                             f"MOT20 {mot20_train} pictures): not saving anything")
        (out / "READY").write_text("ok", encoding="utf-8")
        total = len(list(train_dir.glob("*.jpg")))
        people = len({p.name.split("_")[0] for p in train_dir.glob("*.jpg")})
        print(f"\nround 3 training set: {people} people, {total} pictures -> {out}")
        print(f"crowded exam: {len(list((exam / 'test' / 'query').glob('*.jpg')))} query, "
              f"{len(list((exam / 'test' / 'gallery').glob('*.jpg')))} gallery pictures -> {exam}")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
