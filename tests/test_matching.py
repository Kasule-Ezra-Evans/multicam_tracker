"""Tests for person matching: confidence levels, anchors, and common-sense rules."""
import numpy as np

from multicam.matching import Gallery, l2_normalize, colors_clash

STRICT, POSSIBLE = 0.30, 0.45


def vec(seed, dim=32):
    rng = np.random.RandomState(seed)
    return l2_normalize(rng.randn(dim).astype(np.float32))


def at_distance(base, distance, seed=0):
    """A unit vector whose cosine distance to ``base`` is exactly ``distance``."""
    other = vec(seed + 1000, len(base))
    other = l2_normalize(other - np.dot(other, base) * base)       # orthogonal to base
    cos = 1.0 - distance
    return l2_normalize(cos * base + np.sqrt(max(0.0, 1 - cos * cos)) * other)


def gallery(**kw):
    defaults = dict(strict_threshold=STRICT, possible_threshold=POSSIBLE, margin_threshold=0.05,
                    recent_per_id=5, ttl_seconds=1800)
    defaults.update(kw)
    return Gallery(**defaults)


def track(key, embedding, **extra):
    return dict({"track_key": key, "embedding": embedding}, **extra)


def test_same_embedding_matches_seeded_id_strongly():
    g = gallery()
    g.seed(vec(1), now=0.0, global_id=7)
    result = g.match_tracks([track("c:1", vec(1))], "camA", 1.0)[0]
    assert result["global_id"] == 7 and result["level"] == "strong" and not result["uncertain"]


def test_different_embedding_gets_new_id():
    g = gallery()
    g.seed(vec(1), now=0.0, global_id=7)
    result = g.match_tracks([track("c:1", vec(99))], "camA", 1.0)[0]
    assert result["global_id"] != 7 and result["level"] == "new"


def test_in_between_distance_is_only_possible_and_teaches_nothing():
    g = gallery()
    seed = vec(1)
    g.seed(seed, now=0.0, global_id=7)
    before = len(g.identities[7].embeddings)
    result = g.match_tracks([track("c:1", at_distance(seed, 0.38))], "camB", 1.0)[0]
    assert result["global_id"] == 7 and result["level"] == "possible" and result["uncertain"]
    assert len(g.identities[7].embeddings) == before   # a guess never changes the reference


def test_stranger_cannot_snowball_into_the_selected_person():
    """The reported bug: one wrong merge made the next strangers match more easily."""
    g = gallery()
    man = vec(1)
    g.seed(man, now=0.0, global_id=2)
    lady = at_distance(man, 0.40, seed=5)                 # looks somewhat similar
    first = g.match_tracks([track("c:1", lady)], "camB", 1.0)[0]
    assert first["level"] == "possible"
    # Later the same lady again (almost identical picture) in another camera:
    again = g.match_tracks([track("d:1", at_distance(lady, 0.02, seed=9))], "camC", 2.0)[0]
    assert not (again["global_id"] == 2 and again["level"] == "strong")


def test_clicked_picture_is_never_forgotten():
    g = gallery(recent_per_id=2, max_anchors=1)
    seed = vec(1)
    g.seed(seed, now=0.0, global_id=7)
    for i in range(10):                                  # many confident sightings later
        g.match_tracks([track(f"c:{i}", at_distance(seed, 0.1, seed=i))], f"cam{i}", float(i))
    assert any(np.allclose(a, seed) for a in g.identities[7].anchors)


def test_new_views_become_anchors_only_when_different_enough():
    g = gallery(max_anchors=4)
    seed = vec(1)
    g.seed(seed, now=0.0, global_id=7)
    g.match_tracks([track("c:1", at_distance(seed, 0.05))], "camA", 1.0)   # same view
    assert len(g.identities[7].anchors) == 1
    g.match_tracks([track("c:2", at_distance(seed, 0.25, seed=3))], "camB", 2.0)  # new angle
    assert len(g.identities[7].anchors) == 2


def test_same_camera_sanity_rule():
    g = gallery()
    g.seed(vec(1), now=0.0, global_id=7)
    g.set_active(7, "camA", True)
    assert g.match_tracks([track("c:2", vec(1))], "camA", 1.0)[0]["global_id"] != 7
    assert g.match_tracks([track("b:1", vec(1))], "camB", 1.0)[0]["global_id"] == 7


def test_seen_elsewhere_right_now_needs_a_strong_match():
    g = gallery()
    seed = vec(1)
    g.seed(seed, now=0.0, global_id=7)
    g.set_active(7, "camA", True)
    weak = g.match_tracks([track("b:1", at_distance(seed, 0.38, seed=7))], "camB", 1.0)[0]
    assert weak["global_id"] != 7                         # no "possible" while busy elsewhere
    strong = g.match_tracks([track("c:1", at_distance(seed, 0.1))], "camC", 1.0)[0]
    assert strong["global_id"] == 7                       # overlapping cameras still work


def test_clashing_clothes_downgrade_to_possible():
    assert colors_clash("red", "blue") and not colors_clash("black", "blue")
    g = gallery()
    g.seed(vec(1), now=0.0, global_id=7, color="red")
    result = g.match_tracks([track("c:1", vec(1), color="blue")], "camB", 1.0)[0]
    assert result["global_id"] == 7 and result["level"] == "possible"


def test_poor_evidence_is_never_strong():
    g = gallery()
    g.seed(vec(1), now=0.0, global_id=7)
    result = g.match_tracks([track("c:1", vec(1), quality_ok=False)], "camB", 1.0)[0]
    assert result["level"] == "possible"


def test_rejected_pictures_block_a_link():
    g = gallery()
    seed = vec(1)
    rejected = at_distance(seed, 0.2, seed=4)
    g.seed(seed, now=0.0, global_id=7, negatives=[rejected])
    result = g.match_tracks([track("c:1", at_distance(rejected, 0.01, seed=6))], "camB", 1.0)[0]
    assert result["global_id"] != 7


def test_expiry_removes_unseen_but_keeps_seeded():
    g = gallery(ttl_seconds=10)
    g.seed(vec(1), now=0.0, global_id=7)
    g.match_tracks([track("c:1", vec(2))], "camA", 0.0)
    new_id = [gid for gid in g.identities if gid != 7][0]
    g.expire(now=100.0)
    assert 7 in g.identities and new_id not in g.identities


def test_hungarian_batch_assigns_distinct_ids():
    g = gallery()
    g.seed(vec(1), now=0.0, global_id=1)
    g.seed(vec(2), now=0.0, global_id=2)
    results = g.match_tracks([track("c:1", vec(2)), track("c:2", vec(1))], "camA", 1.0)
    assert [r["global_id"] for r in results] == [2, 1]
