"""Cheap clothing / vehicle colour names for investigation filters.

Not a learned attribute model: the dominant colour name of the upper body
(15-50% of the box height) and lower body (55-90%), from a 24x24 HSV
thumbnail. It costs well under a millisecond per track, runs once per track,
and is good enough for filters such as "red top" or "white car". Lighting and
camera white balance can shift colours, so the UI calls it "approximate".
"""

import cv2
import numpy as np

COLOR_NAMES = ["black", "white", "grey", "red", "orange", "yellow", "green", "blue", "purple", "pink", "brown"]


# Hue (OpenCV 0-179) -> colour label, as a 180-entry lookup table.
_HUE_LUT = np.zeros(180, np.uint8)
for _lo, _hi, _label in ((0, 8, 3), (8, 20, 4), (20, 34, 5), (34, 85, 6), (85, 130, 7), (130, 155, 8),
                         (155, 172, 9), (172, 180, 3)):
    _HUE_LUT[_lo:_hi] = _label


def dominant_color(region):
    """Most common colour name in a BGR region (None if empty). ~0.1 ms."""
    if region is None or region.size == 0 or region.shape[0] < 2 or region.shape[1] < 2:
        return None
    small = cv2.resize(region, (24, 24), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    labels = np.full(h.shape, 2, np.uint8)                      # grey
    chroma = (s >= 60) & (v >= 50)
    labels[chroma] = _HUE_LUT[h[chroma]]
    labels[chroma & (labels == 3) & (v < 130)] = 10            # dark red -> brown
    labels[chroma & (labels == 4) & (v < 130)] = 10            # dark orange -> brown
    labels[(~chroma) & (v > 190) & (v >= 50)] = 1              # white
    labels[v < 50] = 0                                         # black
    return COLOR_NAMES[int(np.bincount(labels, minlength=len(COLOR_NAMES)).argmax())]


def clothing_colors(crop, is_vehicle=False):
    """(upper, lower) colour names for a person crop; (body, "") for a vehicle."""
    if crop is None or crop.size == 0:
        return "", ""
    height, width = crop.shape[:2]
    x1, x2 = int(width * 0.2), max(int(width * 0.8), int(width * 0.2) + 1)
    if is_vehicle:
        body = crop[int(height * 0.25):int(height * 0.75), x1:x2]
        return dominant_color(body) or "", ""
    upper = crop[int(height * 0.15):int(height * 0.5), x1:x2]
    lower = crop[int(height * 0.55):int(height * 0.9), x1:x2]
    return dominant_color(upper) or "", dominant_color(lower) or ""
