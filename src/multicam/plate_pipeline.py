"""Plate processing for a finished car track (or a clicked car crop).

Runs the plate detector and OCR only on selected car crops, scores plates by
sharpness x size x straightness, optionally votes, then normalises and
format-corrects the text.
"""

import time

import cv2
import numpy as np

from .plates import (plate_straightness, perspective_correct, normalize_text,
                     correct_by_format)
from .selection import sharpness_score, size_score, crop_box


def _ocr_read(ocr, plate_crop, expected=None):
    """Call an OCR engine, tolerating the optional expected-length argument."""
    try:
        return ocr.read(plate_crop, expected=expected)
    except TypeError:
        return ocr.read(plate_crop)


def process_car_crops(car_crops, plate_detector, ocr, config, patterns=None, timings=None):
    """Find and read the best plate across a track's car crops.

    car_crops: list of crop dicts (with key 'crop') or raw BGR arrays.
    Returns a dict with raw_text, corrected_text, confidence, confident,
    plate_score, straightness, corners_found, segments_found, segments_expected,
    plate_crop (best plate image or None). If ``timings`` is a dict it receives
    plate_detect_ms and ocr_ms.
    """
    if timings is None:
        timings = {}
    timings.setdefault("plate_detect_ms", 0.0)
    timings.setdefault("ocr_ms", 0.0)
    empty = {"raw_text": "", "corrected_text": "", "confidence": 0.0, "confident": False,
             "plate_score": 0.0, "straightness": 0.0, "corners_found": False,
             "segments_found": 0, "segments_expected": None, "plate_crop": None}
    if plate_detector is None or not car_crops:
        return empty

    weights = config.get("crop_score_weights", {})
    candidates = []
    for item in car_crops:
        car_crop = item["crop"] if isinstance(item, dict) else item
        if car_crop is None or car_crop.size == 0:
            continue
        start = time.perf_counter()
        plates = plate_detector.detect_plates(car_crop)
        timings["plate_detect_ms"] += (time.perf_counter() - start) * 1000.0
        for plate in plates:
            plate_crop = crop_box(car_crop, plate["box"], padding=0.02)
            if plate_crop.size == 0:
                continue
            straight, corners_found, corners = plate_straightness(
                plate_crop, default=config.get("straightness_default", 0.7))
            score = (sharpness_score(plate_crop) ** weights.get("sharpness", 1.0)
                     * size_score(plate_crop) ** weights.get("size", 1.0)
                     * straight ** weights.get("straightness", 1.0))
            candidates.append({"crop": plate_crop, "score": score, "straightness": straight,
                               "corners_found": corners_found, "corners": corners})
    if not candidates:
        return empty

    candidates.sort(key=lambda c: c["score"], reverse=True)
    votes = max(1, int(config.get("plate_votes", 1)))
    chosen = candidates[:votes]

    readings = []
    for candidate in chosen:
        plate_crop = candidate["crop"]
        if config.get("perspective_correction") and candidate["corners"] is not None:
            plate_crop = perspective_correct(plate_crop, candidate["corners"])
        start = time.perf_counter()
        text, confidence = _ocr_read(ocr, plate_crop) if ocr is not None else ("", 0.0)
        timings["ocr_ms"] += (time.perf_counter() - start) * 1000.0
        readings.append((normalize_text(text), float(confidence), candidate))

    # Confidence-weighted vote for the most common text.
    tally = {}
    for text, confidence, _ in readings:
        if text:
            tally[text] = tally.get(text, 0.0) + max(confidence, 0.01)
    if not tally:
        best_text, best_conf = "", 0.0
        best_candidate = chosen[0]
    else:
        best_text = max(tally, key=tally.get)
        best_conf = max(c for t, c, _ in readings if t == best_text)
        best_candidate = next(cand for t, _, cand in readings if t == best_text)

    corrected, _ = correct_by_format(best_text, patterns or [])
    segments_found = getattr(ocr, "segments_found", 0) if ocr is not None else 0
    return {
        "raw_text": best_text,
        "corrected_text": corrected,
        "confidence": round(best_conf, 4),
        "confident": best_conf >= float(config.get("plate_conf_threshold", 0.5)) and bool(best_text),
        "plate_score": round(float(best_candidate["score"]), 3),
        "straightness": round(float(best_candidate["straightness"]), 3),
        "corners_found": bool(best_candidate["corners_found"]),
        "segments_found": segments_found,
        "segments_expected": len(corrected) if corrected else None,
        "plate_crop": best_candidate["crop"],
    }