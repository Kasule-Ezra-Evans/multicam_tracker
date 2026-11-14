"""Where-and-when evidence: homography mapping, evidence sign, file matching, gallery rules."""
import json

import numpy as np

from multicam.geometry import CameraGeometry, as_array
from multicam.matching import Gallery

EDGES_SIM = [0.0, 0.1, 0.2, 0.35, 0.6, 1.0, 2.0]
EDGES_SEQ = [0.0, 0.05, 0.15, 0.3, 0.6, 1.0, 2.0]


def site(frame_count=1000):
    shift_right = [[1.0, 0.0, 100.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]  # camB sees the ground 100 px to the right
    return {"cameras": {"camA": {"width": 1920, "height": 1080, "frame_count": frame_count},
                        "camB": {"width": 1920, "height": 1080, "frame_count": frame_count}},
            "homographies": {"camA>camB": shift_right},
            "evidence": {"k": 23.0, "a": 13.75, "prior_same": 0.043,
                         "same_moment": {"edges": EDGES_SIM, "llr": [5.0, 2.5, 1.4, 0.3, -0.6, -1.3, -2.4]},
                         "one_after": {"edges": EDGES_SEQ, "llr": [2.9, -0.2, -0.9, -1.8, -1.7, -2.0, -2.0],
                                       "max_gap": 20.0}}}


def walk(x0, t0=0.0, seconds=3.0, height=170.0, dx=10.0):
    return as_array([(t0 + i * 0.2, x0 + i * dx, 600.0, height) for i in range(int(seconds / 0.2))])


def test_same_spot_supports_and_elsewhere_contradicts():
    geometry = CameraGeometry(site())
    in_a = walk(500.0)
    shift, details = geometry.evidence("camB", walk(600.0), [("camA", in_a)])  # mapped: 500 + 100 = 600
    assert details["kind"] == "same moment" and details["value"] < 0.05 and shift > 0.2
    shift, details = geometry.evidence("camB", walk(1200.0), [("camA", in_a)])  # 600 px away: 3.5 body heights
    assert details["kind"] == "same moment" and shift < 0


def test_one_after_the_other_walking_speed():
    geometry = CameraGeometry(site())
    before = walk(500.0, t0=0.0, seconds=2.0, dx=0.0)
    shift, details = geometry.evidence("camB", walk(600.0, t0=4.0, dx=0.0), [("camA", before)])
    assert details["kind"] == "one after the other" and shift > 0     # reappears on the same spot
    shift, details = geometry.evidence("camB", walk(1900.0, t0=2.5, dx=0.0), [("camA", before)])
    assert details["kind"] == "one after the other" and shift < 0     # 7 body heights in 0.7 s: impossible


def test_geometry_file_only_for_matching_videos(tmp_path):
    (tmp_path / "site.json").write_text(json.dumps(site()), encoding="utf-8")
    videos = [{"name": "camA", "camera_id": "x1", "width": 1920, "height": 1080, "frame_count": 1000},
              {"name": "camB", "camera_id": "x2", "width": 1920, "height": 1080, "frame_count": 1000}]
    geometry, names = CameraGeometry.for_videos(videos, folder=tmp_path)
    assert geometry is not None and names == {"camA": "x1", "camB": "x2"}
    other = [dict(v, frame_count=999) for v in videos]  # other footage with the same camera names
    assert CameraGeometry.for_videos(other, folder=tmp_path) == (None, None)


def unit(seed):
    v = np.random.default_rng(seed).normal(size=16).astype(np.float32)
    return v / np.linalg.norm(v)


def test_same_spot_overrides_busy_elsewhere():
    """An identity live in another camera only takes strong links, unless it is on the same spot."""
    def gallery_with_live_identity():
        g = Gallery(0.30, 0.50, 0.05)
        g.seed(unit(1), now=0.0, global_id=7, camera_id="camA")
        g.set_active(7, "camA", True)
        return g

    other = unit(2) - float(unit(2) @ unit(1)) * unit(1)   # a direction at right angles to identity 7's picture
    other /= np.linalg.norm(other)
    near = 0.6 * unit(1) + 0.8 * other                      # distance exactly 1 - 0.6 = 0.40: similar, not certain
    distance = 1.0 - float(near @ unit(1))
    assert abs(distance - 0.40) < 1e-4
    track = [{"track_key": "camB:1", "embedding": near, "quality_ok": True}]
    plain = gallery_with_live_identity().match_tracks([dict(track[0])], "camB", now=1.0)
    assert plain[0]["global_id"] != 7               # refused: "already seen in another camera now"
    evidence = {(0, 7): (0.22, {"kind": "same moment", "value": 0.05, "shift": 0.22})}
    joined = gallery_with_live_identity().match_tracks([dict(track[0])], "camB", now=1.0, evidence=evidence)
    assert joined[0]["global_id"] == 7 and joined[0]["level"] == "strong"
    assert "same moment" in joined[0]["reason"]


def test_track_without_pictures_can_only_be_a_possible_link():
    g = Gallery(0.30, 0.50, 0.05)
    g.seed(unit(1), now=0.0, global_id=7, camera_id="camA")
    blank = [{"track_key": "camB:2", "embedding": np.zeros(16, np.float32), "quality_ok": False,
              "appearance_missing": True}]
    alone = Gallery(0.30, 0.50, 0.05)
    alone.seed(unit(1), now=0.0, global_id=7, camera_id="camA")
    assert alone.match_tracks([dict(blank[0])], "camB", now=1.0)[0]["level"] == "new"   # no geometry: unlike anyone
    evidence = {(0, 7): (0.25, {"kind": "same moment", "value": 0.04, "shift": 0.25})}
    result = g.match_tracks(blank, "camB", now=1.0, evidence=evidence, neutral_distance=0.73)
    # 0.73 (appearance says nothing) - 0.25 (same spot) = 0.48: a link for review, never a confident one
    assert result[0]["global_id"] == 7 and result[0]["level"] == "possible"
    assert "no clear picture" in result[0]["reason"]


def test_empty_vector_has_the_models_length():
    """A batch where no track has a picture must not crash with a 256-long model (Intel 0277)."""
    from types import SimpleNamespace
    from multicam.pipeline import Pipeline
    gallery = Gallery(0.30, 0.50, 0.05)
    gallery.seed(np.ones(256, np.float32), now=0.0, global_id=1, camera_id="camA")
    fake = SimpleNamespace(person_gallery=gallery)
    assert Pipeline._embedding_dim(fake, [None, None]) == 256         # from the gallery
    assert Pipeline._embedding_dim(fake, [None, np.zeros(256)]) == 256
    tracks = [{"track_key": "camB:1", "embedding": np.zeros(256, np.float32), "quality_ok": False}]
    assert gallery.match_tracks(tracks, "camB", now=1.0)[0]["level"] == "new"


def test_ensemble_distance_is_the_weighted_average():
    """Joined vectors: cosine distance = weighted average of the members' distances."""
    from multicam.reid import EnsembleReID

    class Fixed:
        def __init__(self, vectors):
            self.vectors = vectors
            self.device = "cpu"

        def embed(self, crops):
            return self.vectors[:len(crops)]

    a = np.stack([unit(1), unit(2)])
    b = np.stack([unit(3)[:8] / np.linalg.norm(unit(3)[:8]), unit(4)[:8] / np.linalg.norm(unit(4)[:8])])
    ensemble = EnsembleReID([Fixed(a), Fixed(b)], [0.7, 0.3])
    crops = [np.zeros((4, 4, 3), np.uint8)] * 2
    v = ensemble.embed(crops)
    expected = 0.7 * (1 - a[0] @ a[1]) + 0.3 * (1 - b[0] @ b[1])
    assert abs((1 - v[0] @ v[1]) - expected) < 1e-5
    track = ensemble.average(v)                  # each model's part averaged and normalised on its own
    assert abs(np.linalg.norm(track) - 1.0) < 1e-5


def test_ensemble_registry_entry_has_no_weight_file():
    """'member_weights' are mixing weights; 'weights' would be read as a file path (that crashed a run)."""
    from multicam.registry import load_registry, weights_path, refresh_status
    entry = load_registry()["models"]["person_reid_ensemble_r2"]
    assert "weights" not in entry and entry["member_weights"] == [0.5, 0.5]
    assert weights_path(entry) is None and refresh_status(entry) == "ready"
