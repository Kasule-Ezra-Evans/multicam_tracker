"""Optional image enhancement, all off by default.

Order when several are enabled: denoise, white balance, gamma, CLAHE,
sharpen (denoise before sharpen so noise is not amplified).
Each step is independent and timed by the caller.
"""

import cv2
import numpy as np


def denoise(image, method="median", ksize=3):
    """Median or bilateral filtering to reduce noise."""
    if method == "bilateral":
        return cv2.bilateralFilter(image, d=ksize * 2 + 1, sigmaColor=50, sigmaSpace=50)
    return cv2.medianBlur(image, ksize if ksize % 2 == 1 else ksize + 1)


def gray_world_white_balance(image):
    """Gray-world white balance: scale channels so their means match."""
    result = image.astype(np.float32)
    means = result.reshape(-1, 3).mean(axis=0)
    gray = float(means.mean())
    for channel in range(3):
        if means[channel] > 1e-6:
            result[:, :, channel] *= gray / means[channel]
    return np.clip(result, 0, 255).astype(np.uint8)


def gamma_correction(image, gamma=1.0):
    """Gamma correction with a lookup table (gamma < 1 brightens)."""
    gamma = max(float(gamma), 1e-3)
    table = np.array([((i / 255.0) ** (1.0 / gamma)) * 255 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(image, table)


def clahe(image, clip_limit=2.0, tile=8):
    """Contrast-limited adaptive histogram equalisation on the L channel."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    light, a_channel, b_channel = cv2.split(lab)
    equaliser = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(tile), int(tile)))
    light = equaliser.apply(light)
    return cv2.cvtColor(cv2.merge((light, a_channel, b_channel)), cv2.COLOR_LAB2BGR)


def unsharp_mask(image, amount=1.0):
    """Unsharp masking: original plus a weighted high-pass component."""
    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=2.0)
    sharpened = cv2.addWeighted(image, 1.0 + float(amount), blurred, -float(amount), 0)
    return sharpened


def apply_preprocessing(image, settings):
    """Apply the enabled steps in the fixed order.

    Returns (image, applied_steps) where applied_steps lists step names.
    """
    applied = []
    if not settings:
        return image, applied
    steps = [
        ("denoise", lambda img, s: denoise(img, s.get("method", "median"), s.get("ksize", 3))),
        ("white_balance", lambda img, s: gray_world_white_balance(img)),
        ("gamma", lambda img, s: gamma_correction(img, s.get("gamma", 1.0))),
        ("clahe", lambda img, s: clahe(img, s.get("clip_limit", 2.0), s.get("tile", 8))),
        ("sharpen", lambda img, s: unsharp_mask(img, s.get("amount", 1.0))),
    ]
    for name, function in steps:
        step_settings = settings.get(name) or {}
        if step_settings.get("enabled"):
            image = function(image, step_settings)
            applied.append(name)
    return image, applied