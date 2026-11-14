"""Round-3 data preparation on tiny fake WILDTRACK / MOT20 zips with the real layouts."""
import io
import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
import prepare_public_crowds as prep  # noqa: E402


def png(color):
    ok, data = cv2.imencode(".png", np.full((1080, 1920, 3), color, np.uint8))
    return data.tobytes()


def test_wildtrack_people_split_by_identity(tmp_path):
    path = tmp_path / "Wildtrack_dataset_full.zip"
    with zipfile.ZipFile(path, "w") as z:
        for frame in (0, 5, 10):
            people = []
            for pid in (10, 11, 13, 25):          # 10, 11 -> exam (last digit 0/1); 13, 25 -> training
                views = [{"viewNum": v, "xmin": 100 + pid, "ymin": 100, "xmax": 180 + pid, "ymax": 300}
                         for v in (0, 3)] + [{"viewNum": 5, "xmin": -1, "ymin": -1, "xmax": -1, "ymax": -1}]
                people.append({"personID": pid, "positionID": 1234, "views": views})
            z.writestr(f"Wildtrack_dataset/annotations_positions/{frame:08d}.json", json.dumps(people))
            for view in range(7):
                z.writestr(f"Wildtrack_dataset/Image_subsets/C{view + 1}/{frame:08d}.png", png(40 * view))
                # macOS extras inside the real WILDTRACK zip (crashed the first Colab run)
                z.writestr(f"Wildtrack_dataset/Image_subsets/C{view + 1}/._{frame:08d}.png", b"MAC-EXTRA")
            z.writestr(f"Wildtrack_dataset/annotations_positions/._{frame:08d}.json", b"MAC-EXTRA")
            z.writestr(f"__MACOSX/Wildtrack_dataset/._{frame:08d}.json", b"MAC-EXTRA")
    train, exam = tmp_path / "train", tmp_path / "exam"
    counts = prep.wildtrack(path, train, exam, per_view=8, min_height=64, dry_run=False)
    train_people = {int(p.name.split("_")[0]) for p in train.glob("*.jpg")}
    exam_people = {int(p.name.split("_")[0]) for p in (exam / "test").rglob("*.jpg")}
    assert train_people == {10013, 10025} and exam_people == {10010, 10011}   # never both
    assert counts["query"] == 4                  # one per person per visible camera (2 people x 2 cameras)
    assert {p.name.split("_")[1] for p in train.glob("*.jpg")} == {"c11s1", "c14s1"}   # view 5 was not visible


def test_mot20_pictures_from_the_video_zip(tmp_path):
    path = tmp_path / "MOT20.zip"
    with zipfile.ZipFile(path, "w") as z:
        for s, seq in enumerate(prep.MOT20_SEQUENCES):
            rows = [f"{f},{pid},{100 + pid},{200},{60},{150},1,1,0.9" for f in (1, 2, 3) for pid in (1, 2)]
            rows.append("1,3,10,10,60,150,1,1,0.1")   # mostly hidden: skipped
            z.writestr(f"MOT20/train/{seq}/gt/gt.txt", "\n".join(rows))
            for f in (1, 2, 3):
                ok, data = cv2.imencode(".jpg", np.full((1080, 1920, 3), 90, np.uint8))
                z.writestr(f"MOT20/train/{seq}/img1/{f:06d}.jpg", data.tobytes())
    train = tmp_path / "train"
    train.mkdir()
    counts = prep.mot20(path, train, per_person=16, min_height=64, min_visibility=0.5, dry_run=False)
    assert counts["people"] == 8 and counts["train"] == 24      # 4 videos x 2 people x 3 frames
    numbers = {int(p.name.split("_")[0]) for p in train.glob("*.jpg")}
    assert numbers == {20001, 20002, 25001, 25002, 30001, 30002, 35001, 35002}
