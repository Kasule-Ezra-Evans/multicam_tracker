"""Tests for plate geometry, fuzzy matching and look-alike correction."""
import numpy as np
import pytest

from multicam.plates import (straightness_from_corners, order_corners,
                             plate_edit_distance, plates_match, correct_by_format,
                             normalize_text)


def rect_corners(w=100, h=30):
    return np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)


def test_straightness_perfect_rectangle():
    assert straightness_from_corners(rect_corners()) == pytest.approx(1.0, abs=1e-6)


def test_straightness_skewed_lower():
    skewed = np.array([[10, 0], [100, 5], [95, 30], [0, 25]], dtype=np.float32)
    assert straightness_from_corners(order_corners(skewed)) < 0.9


def test_normalize_text():
    assert normalize_text("ab c-123") == "ABC123"


def test_look_alike_costs_less():
    # O vs 0 is a look-alike (cheap); O vs X is a full edit.
    assert plate_edit_distance("O", "0") < plate_edit_distance("O", "X")
    assert plate_edit_distance("ABC123", "ABC123") == 0


def test_plates_match_within_edits():
    assert plates_match("ABC123", "ABC123")
    assert plates_match("ABC123", "A8C123", max_edits=1)   # B/8 look-alike
    assert not plates_match("ABC123", "XYZ999", max_edits=1)
    assert not plates_match("", "ABC123")


def test_correct_by_format():
    # Pattern LLLDDD: digits in letter slots and letters in digit slots swap.
    corrected, changed = correct_by_format("AB012S", ["LLLDDD"])
    assert changed
    assert corrected[:3].isalpha()
    assert corrected[3:].isdigit()


def test_correct_by_format_wrong_length_unchanged():
    corrected, changed = correct_by_format("AB12", ["LLLDDD"])
    assert not changed
    assert corrected == "AB12"