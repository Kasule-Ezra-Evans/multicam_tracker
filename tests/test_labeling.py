"""Labelling rules: proposals, edits, leak removal and the dataset export."""
import csv
import json

import cv2
import numpy as np
import pytest

import multicam.labeling as labeling


class ColourEmbedder:
    """Appearance = picture colour (enough to tell the synthetic people apart)."""

    def embed(self, images):
        out = []
        for image in images:
            v = image.reshape(-1, 3).mean(axis=0).astype(np.float32) + 1e-3
            out.append(v / np.linalg.norm(v))
        return np.stack(out)


COLOURS = {"red": (0, 0, 220), "blue": (220, 0, 0), "green": (0, 200, 0)}


def make_dataset(root, rows):
    """rows: (tracklet, camera, window, block, start, end, colour)."""
    folder = root / "tracklets" / "toy"
    (folder / "crops").mkdir(parents=True)
    with open(folder / "tracklets.csv", "w", newline="", encoding="utf-8") as t, \
            open(folder / "crops.csv", "w", newline="", encoding="utf-8") as c:
        tw, cw = csv.writer(t), csv.writer(c)
        tw.writerow(["tracklet", "camera", "window", "block", "start", "end", "crops"])
        cw.writerow(["tracklet", "file", "time", "x1", "y1", "x2", "y2", "conf"])
        for name, camera, window, block, start, end, colour in rows:
            tw.writerow([name, camera, window, block, start, end, 3])
            (folder / "crops" / name).mkdir()
            for k in range(3):
                file = f"crops/{name}/{start + k:09.2f}.jpg"
                cv2.imwrite(str(folder / file), np.full((40, 20, 3), COLOURS[colour], np.uint8))
                cw.writerow([name, file, start + k, 0, 0, 20, 40, 0.9])
    return folder


@pytest.fixture
def toy(tmp_path, monkeypatch):
    monkeypatch.setattr(labeling, "DATASETS", tmp_path / "tracklets")
    monkeypatch.setattr(labeling, "EXPORTS", tmp_path / "reid")
    labeling._CACHE.clear()
    make_dataset(tmp_path, [
        # train window: red seen in cam1 and cam2; blue in cam1 at the SAME time as red
        ("r1", "cam1", "train01", "train", 0, 10, "red"),
        ("r2", "cam2", "train01", "train", 2, 12, "red"),
        ("b1", "cam1", "train01", "train", 0, 10, "blue"),
        ("b2", "cam2", "train01", "train", 15, 20, "blue"),
        # a second red piece in cam1 at the same moment as r1 (impossible to be the same person)
        ("r3", "cam1", "train01", "train", 5, 9, "red"),
        # test window: green in two cameras, and red again (a person who came back -> leak)
        ("g1", "cam1", "test01", "test", 100, 110, "green"),
        ("g2", "cam2", "test01", "test", 101, 111, "green"),
        ("r9", "cam1", "test01", "test", 120, 130, "red"),
    ])
    return labeling.get_dataset("toy", embedder=ColourEmbedder(), model_name="colour",
                                thresholds={"strict": 0.05, "possible": 0.2})


def person_of(ds, name):
    return ds.labels["tracklets"][name]


def test_proposal_groups_lookalikes_but_never_two_at_once(toy):
    toy.window_view("train01")
    assert person_of(toy, "r1") == person_of(toy, "r2")          # same colour, different cameras
    assert person_of(toy, "b1") == person_of(toy, "b2")
    assert person_of(toy, "r3") != person_of(toy, "r1")          # same camera, same moment
    assert person_of(toy, "r1") != person_of(toy, "b1")


def test_edits_merge_split_junk_and_conflict(toy):
    toy.window_view("train01")
    with pytest.raises(ValueError, match="same moment"):
        toy.merge("train01", tracklets=["r1", "r3"])
    toy.split("train01", ["r2"])
    assert person_of(toy, "r2") != person_of(toy, "r1")
    toy.merge("train01", tracklets=["r1", "r2"])
    assert person_of(toy, "r2") == person_of(toy, "r1")
    toy.junk("train01", ["r3"])
    assert person_of(toy, "r3") == labeling.JUNK
    saved = json.loads((toy.folder / "labels.json").read_text())
    assert saved["tracklets"]["r3"] == labeling.JUNK


def test_only_done_windows_count_and_leaks_leave_the_test_set(toy):
    toy.window_view("train01")
    toy.window_view("test01")
    toy.junk("train01", ["r3"])
    assert toy.stats()["train"]["people"] == 0                   # nothing done yet
    toy.set_status("train01", "done")
    toy.set_status("test01", "done")
    stats = toy.stats()
    assert stats["train"]["people"] == 2 and stats["test"]["people"] == 2
    pairs = toy.lookalikes()["pairs"]
    leak = next(p for p in pairs if {person_of(toy, "r1"), person_of(toy, "r9")} == {p["a"], p["b"]})
    assert leak["kind"] == "leak check"
    toy.decide_pair(leak["a"], leak["b"], "same")
    identities, dropped = toy.identities()
    assert person_of(toy, "r9") in dropped                       # removed from test, kept in train
    assert toy.stats()["test"]["people"] == 1


def test_export_layout(toy, tmp_path):
    toy.window_view("train01")
    toy.window_view("test01")
    toy.junk("train01", ["r3"])
    toy.set_status("train01", "done")
    toy.set_status("test01", "done")
    summary = toy.export("toy_export")
    out = tmp_path / "reid" / "toy_export"
    train = sorted(p.name for p in (out / "train").glob("*.jpg"))
    assert len(train) == 12 and train[0].startswith("0001_c")     # r1, r2, b1, b2 x 3 pictures
    query = list((out / "test" / "query").glob("*.jpg"))
    assert len(query) == 2                                       # green: one per camera; red (1 camera) is gallery only
    assert summary["splits"]["test"]["people"] == 2
    assert (out / "dataset.json").exists()


def test_guided_questions_one_at_a_time(toy):
    q = toy.next_question("train01")
    assert not q["done"] and q["question"]["kind"] in ("member", "pair")
    asked = 0
    while not q["done"]:
        kind = q["question"]["kind"]
        toy.answer("train01", q["question"]["id"], "same" if kind == "member" else "different")
        q = toy.next_question("train01")
        asked += 1
        assert asked < 50
    assert toy.labels["windows"]["train01"]["status"] == "done"       # finished by itself
    toy.undo("train01")                                               # undo reopens the window
    assert not toy.next_question("train01")["done"]


def test_guided_different_moves_the_piece_out(toy):
    toy.window_view("train01")
    group = person_of(toy, "r1")
    q = toy.next_question("train01")
    while q["question"]["kind"] != "member" or q["question"]["id"] not in ("m:r1", "m:r2"):
        toy.answer("train01", q["question"]["id"], "same")
        q = toy.next_question("train01")
    piece = q["question"]["id"][2:]
    toy.answer("train01", q["question"]["id"], "different")
    assert person_of(toy, piece) != group or person_of(toy, "r1") != person_of(toy, "r2")


def test_second_look_can_undo_a_wrong_join(toy):
    toy.window_view("train01")
    toy.split("train01", ["b2"])                       # make blue two groups, so a join is asked
    q = toy.next_question("train01")
    while not q["done"]:
        toy.answer("train01", q["question"]["id"], "same")   # say "same" to everything, like a hurried labeller
        q = toy.next_question("train01")
    assert person_of(toy, "b1") == person_of(toy, "b2")
    review = toy.next_join_review()
    while not review["done"]:
        toy.review_join(review["window"], review["index"], "different")
        review = toy.next_join_review()
    assert person_of(toy, "b1") != person_of(toy, "b2")      # the second look separated them again


def test_consistent_grouping_rechecks_the_odd_answer(toy):
    # A, B, D are one person; C was joined to B by mistake (A and D were both said to differ from C)
    people = {p: {"block": "train", "window": f"w{i}", "tracklets": []} for i, p in enumerate("ABCD")}
    toy._done_people = lambda: people
    toy.labels["windows"] = {}
    toy.labels["pairs"] = {"A|B": "same", "A|D": "same", "B|D": "same", "B|C": "same",
                           "A|C": "different", "C|D": "different"}
    cluster, disputed, _ = toy._consistent()
    assert cluster["A"] == cluster["B"] == cluster["D"] != cluster["C"]
    assert disputed == ["B|C"]  # the one answer that disagrees with the rest is asked again
    toy.decide_pair("B", "C", "different")
    assert toy.labels["rechecked"] == {"B|C": "different"}
    cluster, disputed, _ = toy._consistent()
    assert disputed == [] and cluster["C"] != cluster["B"]
    identities, dropped = toy.identities()
    assert len(identities) == 2 and not dropped


def test_implied_pairs_are_not_asked(toy):
    for w in toy.windows():
        toy.window_view(w["window"])
        toy.set_status(w["window"], "done")
    first = toy.lookalikes()["pairs"]
    assert first, "the toy data has lookalikes"
    a, b = first[0]["a"], first[0]["b"]
    toy.decide_pair(a, b, "same")
    for p in toy.lookalikes()["pairs"]:  # nothing already settled by that answer comes back
        assert {p["a"], p["b"]} != {a, b}
