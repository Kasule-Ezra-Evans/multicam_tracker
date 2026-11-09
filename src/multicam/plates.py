"""Plate geometry and text helpers (no model weights needed here).

Straightness: how directly a plate faces the camera, from its four corners.
Fuzzy matching: two plates are the same within a small edit distance, where
look-alike characters (0/O, 1/I, 5/S, 8/B, 2/Z) cost less.
"""

import cv2
import numpy as np

DEFAULT_LOOK_ALIKES = [("0", "O"), ("1", "I"), ("5", "S"), ("8", "B"), ("2", "Z")]


def order_corners(points):
    """Order four points as top-left, top-right, bottom-right, bottom-left."""
    points = np.asarray(points, dtype=np.float32).reshape(4, 2)
    total = points.sum(axis=1)
    diff = np.diff(points, axis=1).ravel()
    return np.array([
        points[np.argmin(total)],   # top-left: smallest x+y
        points[np.argmin(diff)],    # top-right: smallest x-y
        points[np.argmax(total)],   # bottom-right
        points[np.argmax(diff)],    # bottom-left
    ], dtype=np.float32)


def find_plate_corners(plate_bgr):
    """Find the plate's four corners inside a plate crop.

    Looks for the largest convex four-sided contour. Returns ordered corners
    or None when no quadrilateral is found.
    """
    if plate_bgr is None or plate_bgr.size == 0:
        return None
    gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 5, 40, 40)
    edges = cv2.Canny(gray, 40, 160)
    edges = cv2.dilate(edges, np.ones((2, 2), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    height, width = plate_bgr.shape[:2]
    best = None
    best_area = (height * width) * 0.15  # ignore tiny contours
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:10]:
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.03 * perimeter, True)
        area = cv2.contourArea(approx)
        if len(approx) == 4 and cv2.isContourConvex(approx) and area > best_area:
            best = approx.reshape(4, 2)
            best_area = area
    return order_corners(best) if best is not None else None


def straightness_from_corners(corners):
    """Convert four corners to a straightness value in (0, 1].

    Measures how far corner angles are from 90 degrees and how much opposite
    edge lengths differ. 1.0 means a perfect rectangle seen straight on.
    """
    corners = np.asarray(corners, dtype=np.float32)
    angle_penalties = []
    for i in range(4):
        prev = corners[(i - 1) % 4] - corners[i]
        following = corners[(i + 1) % 4] - corners[i]
        norm = np.linalg.norm(prev) * np.linalg.norm(following)
        if norm < 1e-6:
            return 0.05
        cosine = float(np.dot(prev, following) / norm)
        angle = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
        angle_penalties.append(abs(angle - 90.0) / 90.0)
    edges = [float(np.linalg.norm(corners[(i + 1) % 4] - corners[i])) for i in range(4)]
    length_penalties = []
    for a, b in ((0, 2), (1, 3)):
        longest = max(edges[a], edges[b], 1e-6)
        length_penalties.append(abs(edges[a] - edges[b]) / longest)
    penalty = float(np.mean(angle_penalties)) + float(np.mean(length_penalties))
    return float(max(0.05, min(1.0, 1.0 - penalty)))


def plate_straightness(plate_bgr, default=0.7):
    """Straightness of a plate crop; returns (value, corners_found, corners)."""
    corners = find_plate_corners(plate_bgr)
    if corners is None:
        return float(default), False, None
    return straightness_from_corners(corners), True, corners


def perspective_correct(plate_bgr, corners, out_width=192, out_height=64):
    """Warp a plate to a flat rectangle using its four corners."""
    destination = np.array([[0, 0], [out_width - 1, 0],
                            [out_width - 1, out_height - 1], [0, out_height - 1]],
                           dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(np.asarray(corners, dtype=np.float32), destination)
    return cv2.warpPerspective(plate_bgr, matrix, (out_width, out_height))


def normalize_text(text):
    """Uppercase and remove spaces and common separators."""
    return "".join(ch for ch in str(text).upper() if ch.isalnum())


def correct_by_format(text, patterns, look_alikes=None):
    """Correct look-alike characters by position to fit a format pattern.

    patterns: list of strings over {L, D, A} (letter / digit / any).
    Returns (corrected_text, changed). If no pattern has the right length the
    text is returned unchanged.
    """
    look_alikes = look_alikes or DEFAULT_LOOK_ALIKES
    text = normalize_text(text)
    for pattern in patterns:
        if len(pattern) != len(text):
            continue
        corrected = []
        changed = False
        for char, kind in zip(text, pattern):
            replacement = char
            if kind == "D" and not char.isdigit():
                replacement = next((a for a, b in look_alikes if b == char and a.isdigit()), char)
            elif kind == "L" and not char.isalpha():
                replacement = next((b for a, b in look_alikes if a == char and b.isalpha()), char)
            corrected.append(replacement)
            changed = changed or replacement != char
        if changed:
            return "".join(corrected), True
        return text, False
    return text, False


def _edit_cost(a, b, look_alike_pairs, look_alike_cost):
    """Cost of substituting character a with b (look-alikes cost less)."""
    if a == b:
        return 0.0
    for left, right in look_alike_pairs:
        if {a, b} == {left, right}:
            return float(look_alike_cost)
    return 1.0


def plate_edit_distance(text_a, text_b, look_alikes=None, look_alike_cost=0.4):
    """Levenshtein distance where look-alike substitutions cost less than 1."""
    look_alikes = look_alikes or DEFAULT_LOOK_ALIKES
    a, b = normalize_text(text_a), normalize_text(text_b)
    previous = [float(j) for j in range(len(b) + 1)]
    for i, char_a in enumerate(a, start=1):
        current = [float(i)]
        for j, char_b in enumerate(b, start=1):
            current.append(min(
                previous[j] + 1.0,
                current[j - 1] + 1.0,
                previous[j - 1] + _edit_cost(char_a, char_b, look_alikes, look_alike_cost),
            ))
        previous = current
    return previous[-1]


def plates_match(text_a, text_b, max_edits=1, look_alikes=None, look_alike_cost=0.4):
    """True when two plate texts are the same within the allowed edits."""
    if not text_a or not text_b:
        return False
    return plate_edit_distance(text_a, text_b, look_alikes, look_alike_cost) <= float(max_edits)