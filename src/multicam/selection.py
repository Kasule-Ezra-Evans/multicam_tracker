"""Best-crop selection.

Crops (never whole frames) are scored by sharpness, size and, for plates,
straightness. Each track keeps its top-K crops; the first crop is always
kept and a later crop replaces the worst stored one only if it scores higher.
"""

import math

import cv2
import numpy as np


def sharpness_score(crop_bgr, fixed_size=64):
    """Variance of the Laplacian after shrinking to a fixed small size.

    Shrinking makes scores comparable between large and small crops.
    Higher means sharper.
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return 0.0
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (fixed_size, fixed_size), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def size_score(crop_bgr):
    """Square root of the crop area in original-frame pixels."""
    if crop_bgr is None or crop_bgr.size == 0:
        return 0.0
    height, width = crop_bgr.shape[:2]
    return math.sqrt(float(width * height))


def combined_score(sharpness, size, straightness, weights):
    """Weighted product score, computed as a weighted sum of logs.

    score = sharpness^w_sharp * size^w_size * straightness^w_straight
    Ranking by the product equals ranking by the log-sum, which keeps the
    three factors from needing a common scale.
    """
    w_sharp = float(weights.get("sharpness", 1.0))
    w_size = float(weights.get("size", 1.0))
    w_straight = float(weights.get("straightness", 1.0))
    total = 0.0
    for value, weight in ((sharpness, w_sharp), (size, w_size), (straightness, w_straight)):
        if weight != 0.0:
            total += weight * math.log(max(float(value), 1e-6))
    return total


def crop_box(frame, box, padding=0.05, copy=True):
    """Cut a box out of a frame with small padding, clipped to the frame.

    box is (x1, y1, x2, y2) in pixels. Returns the crop (may be empty). With
    ``copy=False`` a view is returned; CropKeeper copies only crops it keeps.
    """
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    pad_x = (x2 - x1) * padding
    pad_y = (y2 - y1) * padding
    x1 = max(0, int(x1 - pad_x))
    y1 = max(0, int(y1 - pad_y))
    x2 = min(width, int(x2 + pad_x))
    y2 = min(height, int(y2 + pad_y))
    if x2 <= x1 or y2 <= y1:
        return np.zeros((0, 0, 3), dtype=np.uint8)
    view = frame[y1:y2, x1:x2]
    return view.copy() if copy else view


class CropKeeper:
    """Keep the best K crops of one track according to the chosen strategy.

    strategy:
      first                        - only the first crop (naive baseline)
      all                          - every crop (expensive baseline)
      sharpness                    - sharpest crops
      sharpness_size               - sharp and large
      sharpness_size_straightness  - as above; straightness only differs for
                                     plates, for people it equals sharpness_size
    """

    def __init__(self, strategy, top_k, weights=None):
        self.strategy = strategy
        self.top_k = max(1, int(top_k))
        self.weights = weights or {"sharpness": 1.0, "size": 1.0, "straightness": 1.0}
        self.crops = []  # list of dicts: crop, score, sharpness, size, frame_index, timestamp, box

    def _score(self, crop, straightness):
        """Score one crop under the active strategy."""
        sharp = sharpness_score(crop)
        size = size_score(crop)
        if self.strategy == "sharpness":
            return combined_score(sharp, size, straightness,
                                  {"sharpness": 1.0, "size": 0.0, "straightness": 0.0}), sharp, size
        if self.strategy == "sharpness_size":
            return combined_score(sharp, size, straightness,
                                  {"sharpness": self.weights.get("sharpness", 1.0),
                                   "size": self.weights.get("size", 1.0), "straightness": 0.0}), sharp, size
        # sharpness_size_straightness (default); for people straightness is 1.0
        return combined_score(sharp, size, straightness, self.weights), sharp, size

    def offer(self, crop, frame_index, timestamp, box, straightness=1.0):
        """Offer one crop; returns True when it was stored."""
        if crop is None or crop.size == 0:
            return False
        if self.strategy == "first" and self.crops:
            return False
        score, sharp, size = self._score(crop, straightness)
        if self.strategy == "spread" and len(self.crops) >= self.top_k:
            # Keep the pictures SPREAD over the track's lifetime: drop one of the two pictures closest
            # in time (the less sharp one). Near-identical frames from one moment add little; views
            # from different moments (angles, poses) separate people far better (Measurement 19).
            items = self.crops + [{"timestamp": timestamp, "score": score, "new": True}]
            order = sorted(range(len(items)), key=lambda i: items[i]["timestamp"])
            gap, a, b = min((items[order[j + 1]]["timestamp"] - items[order[j]]["timestamp"], order[j], order[j + 1])
                            for j in range(len(order) - 1))
            drop = a if items[a]["score"] < items[b]["score"] else b
            if items[drop].get("new"):
                return False
            worst = drop
        elif self.strategy not in ("all", "spread") and len(self.crops) >= self.top_k:
            worst = min(range(len(self.crops)), key=lambda i: self.crops[i]["score"])
            if score <= self.crops[worst]["score"]:
                return False  # rejected: the view is never copied
        else:
            worst = None
        # Own the pixels of kept crops only (a view would pin the whole frame).
        stored = crop.copy() if crop.base is not None else crop
        item = {
            "crop": stored, "score": score, "sharpness": sharp, "size": size,
            "frame_index": frame_index, "timestamp": timestamp, "box": list(box),
        }
        if worst is None:
            self.crops.append(item)
        else:
            self.crops[worst] = item
        return True

    def best(self):
        """Stored crops sorted best-first."""
        return sorted(self.crops, key=lambda item: item["score"], reverse=True)