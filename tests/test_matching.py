"""Tests for gallery matching, the same-camera rule, expiry and car linking."""
import numpy as np
import pytest

from multicam.matching import Gallery, link_car, l2_normalize


def vec(seed):
    rng = np.random.RandomState(seed)
    return l2_normalize(rng.randn(32).astype(np.float32))


def make_gallery(**kw):
    defaults = dict(match_threshold=0.4, margin_threshold=0.05, embeddings_per_id=5,
                    ttl_seconds=1800, object_class="person")
    defaults.update(kw)
    return Gallery(**defaults)


def test_same_embedding_matches_seeded_id():
    gallery = make_gallery()
    gallery.seed(vec(1), now=0.0, global_id=7)
    results = gallery.match_tracks([{"track_key": "c:1", "embedding": vec(1)}], "camA", 1.0)
    assert results[0]["global_id"] == 7
    assert results[0]["matched_by"] == "appearance"


def test_different_embedding_gets_new_id():
    gallery = make_gallery()
    gallery.seed(vec(1), now=0.0, global_id=7)
    results = gallery.match_tracks([{"track_key": "c:1", "embedding": vec(99)}], "camA", 1.0)
    assert results[0]["global_id"] != 7
    assert results[0]["matched_by"] == "new"


def test_same_camera_sanity_rule():
    gallery = make_gallery()
    identity = gallery.seed(vec(1), now=0.0, global_id=7)
    gallery.set_active(7, "camA", True)
    # A second track in camA cannot take ID 7 while it is active there.
    results = gallery.match_tracks([{"track_key": "c:2", "embedding": vec(1)}], "camA", 1.0)
    assert results[0]["global_id"] != 7
    # But the same appearance in another camera can.
    results_b = gallery.match_tracks([{"track_key": "b:1", "embedding": vec(1)}], "camB", 1.0)
    assert results_b[0]["global_id"] == 7


def test_expiry_removes_unseen_but_keeps_seeded():
    gallery = make_gallery(ttl_seconds=10)
    gallery.seed(vec(1), now=0.0, global_id=7)          # seeded: never expires
    gallery.match_tracks([{"track_key": "c:1", "embedding": vec(2)}], "camA", 0.0)  # new id
    new_id = [gid for gid in gallery.identities if gid != 7][0]
    gallery.expire(now=100.0)
    assert 7 in gallery.identities
    assert new_id not in gallery.identities


def test_hungarian_batch_assigns_distinct_ids():
    gallery = make_gallery()
    gallery.seed(vec(1), now=0.0, global_id=1)
    gallery.seed(vec(2), now=0.0, global_id=2)
    tracks = [{"track_key": "c:1", "embedding": vec(2)}, {"track_key": "c:2", "embedding": vec(1)}]
    results = gallery.match_tracks(tracks, "camA", 1.0)
    assert results[0]["global_id"] == 2
    assert results[1]["global_id"] == 1


def car_gallery():
    return make_gallery(object_class="car", id_start=1000000, match_threshold=0.3)


def test_car_plate_first():
    gallery = car_gallery()
    gallery.seed(vec(1), now=0.0, global_id=1000000, plate="ABC123")
    result = link_car({"track_key": "c:1", "plate": "ABC123", "embedding": vec(50)},
                      gallery, "camB", 1.0)
    assert result["global_id"] == 1000000
    assert result["matched_by"] == "plate"


def test_car_appearance_fallback_when_no_plate():
    gallery = car_gallery()
    gallery.seed(vec(1), now=0.0, global_id=1000000)
    result = link_car({"track_key": "c:1", "plate": None, "embedding": vec(1)},
                      gallery, "camB", 1.0)
    assert result["global_id"] == 1000000
    assert result["matched_by"] == "appearance"


def test_conflicting_plates_veto_appearance():
    gallery = car_gallery()
    gallery.seed(vec(1), now=0.0, global_id=1000000, plate="ABC123")
    # Same appearance but a different confident plate must NOT match.
    result = link_car({"track_key": "c:1", "plate": "XYZ999", "embedding": vec(1)},
                      gallery, "camB", 1.0)
    assert result["global_id"] != 1000000
    assert result["matched_by"] == "new"


def test_plateless_id_adopts_confident_plate():
    gallery = car_gallery()
    gallery.seed(vec(1), now=0.0, global_id=1000000)  # no plate yet
    result = link_car({"track_key": "c:1", "plate": "ABC123", "embedding": vec(1)},
                      gallery, "camB", 1.0, mode="plate_then_appearance")
    assert result["global_id"] == 1000000
    assert gallery.identities[1000000].plate == "ABC123"


def test_plate_mode_ignores_appearance():
    gallery = car_gallery()
    gallery.seed(vec(1), now=0.0, global_id=1000000)
    result = link_car({"track_key": "c:1", "plate": None, "embedding": vec(1)},
                      gallery, "camB", 1.0, mode="plate")
    assert result["matched_by"] == "new"  # appearance not used in plate mode