"""Whole-life descriptions (crop_refresh): pictures spread in time, and one description per track."""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from multicam.consolidate import keep_last_descriptions  # noqa: E402
from multicam.selection import CropKeeper  # noqa: E402


def picture(seed):
    rng = np.random.RandomState(seed)
    return rng.randint(0, 255, (120, 50, 3)).astype(np.uint8)


def test_spread_keeper_keeps_pictures_spread_over_time():
    keeper = CropKeeper("spread", 4)
    for t in range(40):                       # 40 pictures at 0.1 s, then one much later
        keeper.offer(picture(t), t, t * 0.1, [0, 0, 50, 120])
    keeper.offer(picture(99), 99, 30.0, [0, 0, 50, 120])
    times = sorted(c["timestamp"] for c in keeper.crops)
    assert len(times) == 4
    assert times[-1] == 30.0                  # the late view is kept
    assert min(b - a for a, b in zip(times, times[1:])) >= 0.5   # no near-duplicates from one moment


def test_keep_last_description_per_track(tmp_path):
    rows = [("c:1", [1, 0, 0]), ("c:2", [0, 1, 0]), ("c:1", [0, 0, 1])]   # c:1 described again at its end
    with open(tmp_path / "track_embeddings.csv", "w", newline="", encoding="utf-8") as handle:
        w = csv.writer(handle)
        w.writerow(["track_key", "camera", "class", "time", "global_id", "plate", "embedding"])
        for key, v in rows:
            w.writerow([key, "c", "person", 1.0, 7, "", ";".join(str(x) for x in v)])
    with open(tmp_path / "embeddings_index.csv", "w", encoding="utf-8") as handle:
        handle.write("track_key,class,global_id,dim\n")
        for key, _ in rows:
            handle.write(f"{key},person,7,3\n")
    np.array([v for _, v in rows], np.float32).tofile(tmp_path / "embeddings.f32")
    assert keep_last_descriptions(tmp_path) == 1
    kept = list(csv.DictReader(open(tmp_path / "track_embeddings.csv", encoding="utf-8")))
    assert [(r["track_key"], r["embedding"]) for r in kept] == [("c:2", "0;1;0"), ("c:1", "0;0;1")]
    index = list(csv.DictReader(open(tmp_path / "embeddings_index.csv", encoding="utf-8")))
    data = np.fromfile(tmp_path / "embeddings.f32", np.float32).reshape(-1, 3)
    assert [r["track_key"] for r in index] == ["c:2", "c:1"] and data.tolist() == [[0, 1, 0], [0, 0, 1]]
    assert keep_last_descriptions(tmp_path) == 0          # already one per track
