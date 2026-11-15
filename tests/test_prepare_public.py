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


def test_stages_then_assemble(tmp_path, monkeypatch):
    """part wildtrack + part mot20 (each with DONE) + assemble -> READY; an unfinished part is refused."""
    from types import SimpleNamespace
    (tmp_path / "w").mkdir()
    (tmp_path / "m").mkdir()
    test_wildtrack_people_split_by_identity(tmp_path / "w")
    test_mot20_pictures_from_the_video_zip(tmp_path / "m")
    zips = {"Wildtrack_dataset_full.zip": tmp_path / "w" / "Wildtrack_dataset_full.zip",
            "MOT20.zip": tmp_path / "m" / "MOT20.zip"}
    monkeypatch.setattr(prep, "download", lambda url, dest: zips[Path(dest).name])
    args = SimpleNamespace(wildtrack_per_view=8, mot20_per_person=16, min_height=64, min_visibility=0.5, keep_zip=True)
    prep.part("wildtrack", tmp_path / "parts" / "wildtrack", tmp_path, args)
    prep.part("mot20", tmp_path / "parts" / "mot20", tmp_path, args)
    plaza = tmp_path / "plaza"
    for split in ("train", "val/query", "val/gallery", "test/query", "test/gallery"):
        (plaza / split).mkdir(parents=True)
    cv2.imwrite(str(plaza / "train" / "0001_c1s1_000001_00.jpg"), np.zeros((128, 64, 3), np.uint8))
    (plaza / "dataset.json").write_text("{}", encoding="utf-8")
    out, exam = tmp_path / "r3", tmp_path / "exam"
    prep.assemble(plaza, [tmp_path / "parts" / "wildtrack", tmp_path / "parts" / "mot20"], out, exam)
    assert (out / "READY").exists() and (exam / "test" / "query").exists()
    people = {int(p.name.split("_")[0]) for p in (out / "train").glob("*.jpg")}
    assert 1 in people and 10013 in people and 20001 in people and 10010 not in people   # exam people never trained
    (tmp_path / "parts" / "mot20" / "DONE").unlink()
    import pytest
    with pytest.raises(SystemExit):
        prep.assemble(plaza, [tmp_path / "parts" / "wildtrack", tmp_path / "parts" / "mot20"], out, exam)


def test_zip_with_wrapped_positions_is_repaired(tmp_path):
    """WILDTRACK's 6.8 GB zip (made on a Mac) stores positions minus 4 GB with no ZIP64 correction.
    Same flaw in miniature: positions stored minus the start of the 2nd file; open_zip must still read all."""
    import struct as st
    path = tmp_path / "wrapped.zip"
    files = {"big.bin": bytes(range(256)) * 40, "Wildtrack_dataset/annotations_positions/00000000.json": b"[]",
             "x/C1/00000000.png": b"PNGDATA"}
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
        for name, data in files.items():
            z.writestr(name, data)
    with zipfile.ZipFile(path) as z:
        wrap = z.infolist()[1].header_offset
    data = bytearray(path.read_bytes())
    end = data.rfind(b"PK\x05\x06")
    cd = st.unpack("<I", data[end + 16:end + 20])[0]
    pos = cd
    while data[pos:pos + 4] == b"PK\x01\x02":
        offset = st.unpack("<I", data[pos + 42:pos + 46])[0]
        data[pos + 42:pos + 46] = st.pack("<I", offset % wrap if offset >= wrap else offset)
        nl, el, cl = st.unpack("<3H", data[pos + 28:pos + 34])
        pos += 46 + nl + el + cl
    data[end + 16:end + 20] = st.pack("<I", cd - wrap)
    path.write_bytes(bytes(data))
    import pytest
    with pytest.raises(zipfile.BadZipFile):          # what Colab hit
        with zipfile.ZipFile(path) as z:
            [z.read(n) for n in z.namelist()]
    z = prep.open_zip(path, wrap=wrap)
    assert {n: z.read(n) for n in z.namelist()} == files
    plain = tmp_path / "plain.zip"                   # a normal zip is left untouched
    with zipfile.ZipFile(plain, "w") as w:
        w.writestr("a.txt", b"hello")
    assert prep.open_zip(plain).read("a.txt") == b"hello"


def test_mot17_exam_halves_are_cameras(tmp_path):
    """MOT17 exam: first/second half of a video = two cameras; queries only for people seen in both halves."""
    path = tmp_path / "MOT17.zip"
    with zipfile.ZipFile(path, "w") as z:
        for seq in prep.MOT17_SEQUENCES:
            rows = [f"{f},1,100,200,60,150,1,1,0.9" for f in range(1, 11)]          # person 1: frames 1-10
            rows += [f"{f},2,300,200,60,150,1,1,0.9" for f in range(1, 4)]          # person 2: first half only
            z.writestr(f"MOT17/train/{seq}-FRCNN/gt/gt.txt", "\n".join(rows))
            z.writestr(f"MOT17/train/{seq}-DPM/gt/gt.txt", "1,9,1,1,60,150,1,1,0.9")  # duplicate copy: ignored
            for f in range(1, 11):
                ok, data = cv2.imencode(".jpg", np.full((1080, 1920, 3), 90, np.uint8))
                z.writestr(f"MOT17/train/{seq}-FRCNN/img1/{f:06d}.jpg", data.tobytes())
    exam = tmp_path / "exam"
    counts = prep.mot17_exam(path, exam, per_half=4, min_height=64, min_visibility=0.5)
    queries = list((exam / "test" / "query").glob("*.jpg"))
    assert counts["people"] == 14 and len(queries) == 14           # person 1: one query per half, 7 videos
    assert {int(q.name.split("_")[0]) % 1000 for q in queries} == {1}
    cams = {q.name.split("_")[1] for q in queries if q.name.startswith("40001_")}
    assert cams == {"c31s1", "c32s1"}                              # MOT17-02: halves are cameras 31 and 32
    assert any(g.name.startswith("40002_") for g in (exam / "test" / "gallery").glob("*.jpg"))  # distractor
