#!/usr/bin/env python3
"""Render synthetic licence-plate images for bootstrapping OCR training.

Produces plate-like text with random fonts, backgrounds, blur, noise,
perspective and brightness, plus a labels.csv. Runs with Pillow/OpenCV only
(no PyTorch), so it works on this machine. Use the output to train train_crnn.py
or train_char_cnn.py on a torch machine, or as a quick visual sanity check.

Usage:
  python make_synthetic_plates.py --out data/synthetic_plates --count 500
"""

import argparse
import csv
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
DIGITS = "0123456789"


def available_fonts():
    """A few bundled/system TTF fonts to vary the rendering."""
    import matplotlib.font_manager as font_manager
    names = ["DejaVu Sans", "DejaVu Sans Mono", "DejaVu Serif"]
    paths = []
    for name in names:
        try:
            paths.append(font_manager.findfont(name))
        except Exception:
            pass
    return paths or [None]


def random_text():
    """A plate-like string: 3 letters then 4 digits (generic example)."""
    return "".join(random.choice(LETTERS) for _ in range(3)) + \
           "".join(random.choice(DIGITS) for _ in range(4))


def render_plate(text, font_path, rng):
    """Render one plate with random appearance degradations."""
    height, width = 64, 240
    background = tuple(int(rng.integers(180, 256)) for _ in range(3))
    image = Image.new("RGB", (width, height), background)
    draw = ImageDraw.Draw(image)
    font_size = int(rng.integers(36, 46))
    font = ImageFont.truetype(font_path, font_size) if font_path else ImageFont.load_default()
    text_color = tuple(int(rng.integers(0, 60)) for _ in range(3))
    box = draw.textbbox((0, 0), text, font=font)
    x = (width - (box[2] - box[0])) // 2 - box[0]
    y = (height - (box[3] - box[1])) // 2 - box[1]
    draw.text((x, y), text, fill=text_color, font=font)
    array = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

    # Perspective warp (mild).
    src = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    jitter = rng.integers(-8, 9, size=(4, 2))
    dst = src + jitter
    matrix = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
    array = cv2.warpPerspective(array, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE)

    # Brightness / contrast.
    array = np.clip(array.astype(np.float32) * rng.uniform(0.6, 1.3) + rng.integers(-30, 31), 0, 255).astype(np.uint8)
    # Blur.
    if rng.random() < 0.5:
        ksize = int(rng.choice([3, 5]))
        array = cv2.GaussianBlur(array, (ksize, ksize), 0)
    # Noise.
    if rng.random() < 0.5:
        noise = rng.normal(0, rng.uniform(2, 10), array.shape)
        array = np.clip(array.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return array


def main():
    """Generate --count synthetic plates and a labels.csv."""
    parser = argparse.ArgumentParser(description="Generate synthetic licence plates.")
    parser.add_argument("--out", default="data/synthetic_plates")
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    fonts = available_fonts()
    rows = []
    for index in range(args.count):
        text = random_text()
        image = render_plate(text, random.choice(fonts), rng)
        filename = f"plate_{index:05d}.jpg"
        cv2.imwrite(str(out / "images" / filename), image)
        rows.append({"filename": filename, "text": text})
    with open(out / "labels.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["filename", "text"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} synthetic plates to {out}")


if __name__ == "__main__":
    main()