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

Works in stages, so an interrupted Colab session loses at most one stage:
  python prepare_public_crowds.py part wildtrack --to data/parts/wildtrack   # download, convert, DONE marker
  python prepare_public_crowds.py part mot20 --to data/parts/mot20
  python prepare_public_crowds.py assemble --plaza data/ug_plaza_v2 --parts data/parts/wildtrack,data/parts/mot20
      --out data/ug_plaza_r3 --exam data/wildtrack_exam                        # READY marker
  python prepare_public_crowds.py count-mot20 --labels MOT20Labels.zip      # counts only
"""

import argparse
import io
import json
import shutil
import struct
import subprocess
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

WILDTRACK_URL = "http://documents.epfl.ch/groups/c/cv/cvlab-unit/www/data/Wildtrack/Wildtrack_dataset_full.zip"
MOT20_URL = "https://motchallenge.net/data/MOT20.zip"
MOT20_SEQUENCES = ("MOT20-01", "MOT20-02", "MOT20-03", "MOT20-05")
MOT17_URL = "https://motchallenge.net/data/MOT17.zip"
MOT17_SEQUENCES = ("MOT17-02", "MOT17-04", "MOT17-05", "MOT17-09", "MOT17-10", "MOT17-11", "MOT17-13")
EXAM_DIGITS = (0, 1, 2)          # WILDTRACK person IDs ending in these digits = the crowded exam


def download(url, dest):
    dest = Path(dest)
    if dest.exists() and zipfile.is_zipfile(dest):
        print(f"have {dest.name}")
        return dest
    print(f"downloading {url} (large: this takes a while, do not stop it) ...", flush=True)
    subprocess.run(["wget", "-c", "--tries=30", "--retry-connrefused", "--waitretry=10", "--read-timeout=60",
                    "-q", "--show-progress", "--progress=bar:force:noscroll", url, "-O", str(dest)], check=True)
    if not zipfile.is_zipfile(dest):
        raise SystemExit(f"{dest.name} is incomplete: run again (the download continues where it stopped)")
    return dest


ZIP_WRAP = 2 ** 32


def open_zip(path, wrap=ZIP_WRAP):
    """Open a zip, repairing big archives made on a Mac (WILDTRACK, 6.8 GB): past 4 GB they store every
    file position minus 4 GB, without the ZIP64 fields that should correct it, so Python reads the wrong
    place ("Bad magic number for file header"). Each entry is found where its header really is."""
    z = zipfile.ZipFile(path)
    fp = z.fp
    size = fp.seek(0, 2)
    moved = 0
    for info in z.infolist():
        name = info.orig_filename.encode("utf-8" if info.flag_bits & 0x800 else "cp437")
        for offset in range(info.header_offset % wrap, size, wrap):
            fp.seek(offset)
            head = fp.read(30)
            if (len(head) == 30 and head[:4] == b"PK\x03\x04"
                    and fp.read(struct.unpack("<H", head[26:28])[0]) == name):
                break
        else:
            raise SystemExit(f"{Path(path).name}: {info.filename} is missing (damaged download: delete the zip "
                             f"and run again)")
        if offset != info.header_offset:
            info.header_offset = offset
            moved += 1
    if moved:
        end = z.start_dir                  # newer Pythons check entries do not overlap: recompute their ends
        for info in sorted(z.infolist(), key=lambda i: i.header_offset, reverse=True):
            if hasattr(info, "_end_offset"):
                info._end_offset = end
            end = info.header_offset
        print(f"{Path(path).name}: repaired the positions of {moved} of {len(z.infolist())} files "
              f"(zip made on a Mac, larger than 4 GB)")
    return z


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
    z = open_zip(zip_path)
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
    z = open_zip(zip_path) if zip_path else None
    labels = open_zip(labels_zip) if labels_zip else z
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


def mot17_exam(zip_path, exam_dir, per_half, min_height, min_visibility, labels_zip=None):
    """A SECOND crowded exam, never trained on: MOT17 (other places than MOT20 and WILDTRACK).

    One camera per video, so the exam is "find this person again later": the first and second half of
    each video count as two cameras (the Market protocol ignores same-camera matches). Query = the
    middle picture of a person's visits in one half, for people seen in both halves; gallery = up to
    ``per_half`` pictures per person per half, of EVERYONE (the others are the distractors).
    Only the FRCNN copy of each video is used (MOT17 ships the same frames three times)."""
    import cv2
    z = open_zip(zip_path) if zip_path else None
    labels = open_zip(labels_zip) if labels_zip else z
    names = real_files(labels.namelist())
    image_names = set(real_files(z.namelist())) if z is not None else set()
    counts = defaultdict(int)
    for s, seq in enumerate(MOT17_SEQUENCES):
        gt_name = next(n for n in names if n.endswith(f"{seq}-FRCNN/gt/gt.txt"))
        gt = np.loadtxt(io.BytesIO(labels.read(gt_name)), delimiter=",")
        keep = ((gt[:, 6] == 1) & (gt[:, 7] == 1) & (gt[:, 8] >= min_visibility)
                & (gt[:, 5] >= min_height) & (gt[:, 4] >= min_height / 4))
        rows = gt[keep]
        half = rows[:, 0].max() / 2.0
        wanted = defaultdict(list)    # frame -> [(pid, box, role, half, k)]
        queries = 0
        for pid in np.unique(rows[:, 1]).astype(int):
            mine = rows[rows[:, 1] == pid]
            mine = mine[np.argsort(mine[:, 0])]
            parts = [mine[mine[:, 0] < half], mine[mine[:, 0] >= half]]
            both = all(len(x) for x in parts)
            for h, visits in enumerate(parts):
                visits = evenly(list(visits), per_half)
                middle = len(visits) // 2
                for k, r in enumerate(visits):
                    role = "query" if both and k == middle else "gallery"
                    queries += role == "query"
                    wanted[int(r[0])].append((pid, (r[2], r[3], r[2] + r[4], r[3] + r[5]), role, h, k))
        print(f"{seq}: {len(np.unique(rows[:, 1]))} people, {queries} queries")
        counts["people"] += len(np.unique(rows[:, 1]))
        if z is None:
            counts["query"] += queries
            continue
        prefix = gt_name[: -len("gt/gt.txt")]
        for frame, jobs in sorted(wanted.items()):
            name = f"{prefix}img1/{frame:06d}.jpg"
            if name not in image_names:
                continue
            image = cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_COLOR)
            for pid, box, role, h, k in jobs:
                piece = crop(image, box, min_height)
                if piece is None:
                    continue
                folder = Path(exam_dir) / "test" / role
                folder.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(folder / f"{40000 + 1000 * s + pid}_c{31 + 2 * s + h}s1_{frame:06d}_{h}{k:02d}.jpg"),
                            piece, [cv2.IMWRITE_JPEG_QUALITY, 92])
                counts[role] += 1
    print("MOT17 exam pictures:", dict(counts))
    return dict(counts)


LICENCES = {
    "WILDTRACK": "research use; cite Chavdarova et al., CVPR 2018 (no licence text on the download page)",
    "MOT20": "CC BY-NC-SA 3.0 (non-commercial, share-alike); cite Dendorfer et al. 2020",
    "MOT17": "CC BY-NC-SA 3.0 (non-commercial, share-alike); cite Milan et al. 2016 (MOT16/17)",
    "ug_plaza": "public plaza footage, labelled by us"}


def part(name, to, downloads, args):
    """Download one public dataset, convert it, write DONE; the big zip is deleted afterwards."""
    to = Path(to)
    if to.exists():
        shutil.rmtree(to)
    (to / "train").mkdir(parents=True)
    if name == "wildtrack":
        source = download(WILDTRACK_URL, downloads / "Wildtrack_dataset_full.zip")
        counts = wildtrack(source, to / "train", to / "exam", args.wildtrack_per_view, args.min_height, False)
        ok = counts.get("train", 0) > 0 and counts.get("query", 0) > 0
    elif name == "mot17exam":       # exam only: nothing goes to train/
        source = download(MOT17_URL, downloads / "MOT17.zip")
        counts = mot17_exam(source, to / "exam", args.mot17_per_half, args.min_height, args.min_visibility)
        ok = counts.get("query", 0) > 0 and counts.get("gallery", 0) > 0
    else:
        source = download(MOT20_URL, downloads / "MOT20.zip")
        counts = mot20(source, to / "train", args.mot20_per_person, args.min_height, args.min_visibility, False)
        ok = counts.get("train", 0) > 0
    if not ok:
        raise SystemExit(f"{name}: nothing usable came out ({counts}): not marking it done")
    licence = LICENCES[{"mot20": "MOT20", "mot17exam": "MOT17"}.get(name, "WILDTRACK")]
    (to / "DONE").write_text(json.dumps({"source": name, "counts": counts, "licence": licence}), encoding="utf-8")
    if not args.keep_zip:
        Path(source).unlink(missing_ok=True)   # frees 5-7 GB of Colab disk
    print(f"{name} done: {counts}")


def assemble(plaza, parts, out, exam):
    """Our plaza dataset + the finished parts -> the round-3 training set (READY marker)."""
    out, exam = Path(out), Path(exam)
    for folder in (out, exam):
        if folder.exists():
            shutil.rmtree(folder)
    shutil.copytree(plaza, out, ignore=shutil.ignore_patterns("features_*", "adapter_*", "scores_*"))
    summary = {"plaza_train_pictures": len(list((out / "train").glob("*.jpg"))), "sources": {}}
    for folder in parts:
        folder = Path(folder)
        done = folder / "DONE"
        if not done.exists():
            raise SystemExit(f"{folder} is not finished (no DONE marker)")
        info = json.loads(done.read_text(encoding="utf-8"))
        for picture in (folder / "train").glob("*.jpg"):
            shutil.copyfile(picture, out / "train" / picture.name)
        if (folder / "exam").exists():
            shutil.copytree(folder / "exam", exam)
        summary["sources"][info["source"]] = info["counts"]
    if not (exam / "test" / "query").exists():
        raise SystemExit("no crowded exam (the WILDTRACK part is missing)")
    summary["licences"] = LICENCES
    summary["exam"] = f"WILDTRACK people whose ID ends in {EXAM_DIGITS}: never in training"
    data = json.loads((out / "dataset.json").read_text(encoding="utf-8"))
    data.update(summary)
    data["dataset"] = out.name
    (out / "dataset.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
    (exam / "dataset.json").write_text(json.dumps({"dataset": exam.name, "source": "WILDTRACK held-out people",
                                                   "licence": LICENCES["WILDTRACK"]}, indent=1), encoding="utf-8")
    (out / "READY").write_text("ok", encoding="utf-8")
    people = len({p.name.split("_")[0] for p in (out / "train").glob("*.jpg")})
    print(f"round 3 training set: {people} people, {len(list((out / 'train').glob('*.jpg')))} pictures -> {out}")
    print(f"crowded exam: {len(list((exam / 'test' / 'query').glob('*.jpg')))} query, "
          f"{len(list((exam / 'test' / 'gallery').glob('*.jpg')))} gallery pictures -> {exam}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("part", help="download and convert one public dataset")
    one.add_argument("name", choices=["wildtrack", "mot20", "mot17exam"])
    one.add_argument("--to", required=True)
    one.add_argument("--downloads", default="/content/public")
    one.add_argument("--keep-zip", action="store_true")
    one.add_argument("--wildtrack-per-view", type=int, default=8, help="pictures per person per camera")
    one.add_argument("--mot20-per-person", type=int, default=16)
    one.add_argument("--mot17-per-half", type=int, default=8, help="exam pictures per person per half video")
    one.add_argument("--min-height", type=int, default=64)
    one.add_argument("--min-visibility", type=float, default=0.5)
    joined = sub.add_parser("assemble", help="plaza dataset + finished parts -> round-3 training set")
    joined.add_argument("--plaza", required=True)
    joined.add_argument("--parts", required=True, help="comma-separated part folders")
    joined.add_argument("--out", required=True)
    joined.add_argument("--exam", required=True)
    count = sub.add_parser("count-mot20", help="MOT20 counts from MOT20Labels.zip only")
    count.add_argument("--labels", required=True)
    count.add_argument("--mot20-per-person", type=int, default=16)
    count.add_argument("--min-height", type=int, default=64)
    count.add_argument("--min-visibility", type=float, default=0.5)
    args = parser.parse_args()
    if args.command == "part":
        downloads = Path(args.downloads)
        downloads.mkdir(parents=True, exist_ok=True)
        part(args.name, args.to, downloads, args)
    elif args.command == "assemble":
        assemble(args.plaza, [x for x in args.parts.split(",") if x], args.out, args.exam)
    else:
        mot20(None, None, args.mot20_per_person, args.min_height, args.min_visibility, True, labels_zip=args.labels)


if __name__ == "__main__":
    main()
