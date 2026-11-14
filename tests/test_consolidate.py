"""Joining identities after a run: same person joined, two people at once never joined."""
import csv

import numpy as np

from multicam.consolidate import consolidate


def write(path, fields, rows):
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def unit(seed):
    v = np.random.default_rng(seed).normal(size=32).astype(np.float32)
    return v / np.linalg.norm(v)


def test_same_person_joined_but_never_two_people_at_once(tmp_path):
    person, other = unit(1), unit(2)
    near = person + 0.05 * unit(3)
    near /= np.linalg.norm(near)
    lookalike = person + 0.25 * unit(4)          # close to the person, but less close than ``near``
    lookalike /= np.linalg.norm(lookalike)
    # (track, identity, camera, first, last, vector)
    tracks = [("c1:1", "10", "c1", 0, 10, person),     # identity 10
              ("c2:1", "12", "c2", 20, 30, near),      # the same person later in camera 2, split as 12
              ("c3:1", "13", "c3", 40, 50, other),     # someone else
              ("c1:2", "14", "c1", 5, 8, lookalike)]   # looks alike but in camera 1 AT THE SAME TIME as 10
    write(tmp_path / "identities.csv", ["track_key", "global_id", "class", "first_time", "last_time", "level"],
          [{"track_key": k, "global_id": g, "class": "person", "first_time": a, "last_time": b, "level": "new"}
           for k, g, _, a, b, _ in tracks])
    write(tmp_path / "track_embeddings.csv", ["track_key", "camera", "class", "time", "global_id", "plate", "embedding"],
          [{"track_key": k, "camera": c, "class": "person", "time": a, "global_id": g, "plate": "",
            "embedding": ";".join(f"{x:.6f}" for x in v)} for k, g, c, a, _, v in tracks])
    write(tmp_path / "tracks.csv", ["camera", "frame_index", "timestamp", "class", "track_key", "x1", "y1", "x2", "y2",
                                    "global_id"],
          [{"camera": c, "frame_index": 0, "timestamp": a, "class": "person", "track_key": k,
            "x1": 0, "y1": 0, "x2": 10, "y2": 30, "global_id": g} for k, g, c, a, _, _ in tracks])
    (tmp_path / "manifest.json").write_text('{"videos": []}', encoding="utf-8")
    summary = consolidate(tmp_path, threshold=0.45)
    assert summary["identities_joined"] == 1
    ids = {r["track_key"]: r["global_id"] for r in csv.DictReader(open(tmp_path / "identities.csv", encoding="utf-8"))}
    assert ids["c2:1"] == "10"                     # joined into the older identity
    assert ids["c3:1"] == "13" and ids["c1:2"] == "14"  # different person; and never two people at once
    boxes = {r["track_key"]: r["global_id"] for r in csv.DictReader(open(tmp_path / "tracks.csv", encoding="utf-8"))}
    assert boxes["c2:1"] == "10"                   # every result file agrees
    merges = list(csv.DictReader(open(tmp_path / "merges.csv", encoding="utf-8")))
    assert merges[0]["from"] == "12" and merges[0]["into"] == "10"
