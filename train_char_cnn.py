#!/usr/bin/env python3
"""Train a small LeNet-style character CNN for the seg_cnn OCR engine.

REQUIRES PYTORCH. Run on a torch machine (Colab/Kaggle) if PyTorch is blocked
here. Characters are rendered from fonts (synthetic) or supplied as segmented
crops. Exports an ONNX classifier.

Usage:
  python train_char_cnn.py --epochs 10 --out models/ocr/char_cnn.onnx
  python train_char_cnn.py --smoke
"""

import argparse
import sys
from pathlib import Path

CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
SIZE = 32


def require_torch():
    """Import torch or exit with instructions."""
    try:
        import torch  # noqa: F401
        return torch
    except ImportError:
        print("PyTorch required. Run on a torch machine, then add the ONNX via manage_models.py add --type ocr.")
        sys.exit(1)


def render_chars(torch):
    """Render one noisy image per character as training data."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    import matplotlib.font_manager as font_manager
    font = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 24)
    images, labels = [], []
    rng = np.random.RandomState(0)
    for index, char in enumerate(CHARS):
        for variant in range(8):
            image = Image.new("L", (SIZE, SIZE), int(rng.integers(180, 256)))
            draw = ImageDraw.Draw(image)
            draw.text((6 + int(rng.integers(-2, 3)), 2 + int(rng.integers(-2, 3))),
                      char, fill=int(rng.integers(0, 60)), font=font)
            array = np.array(image, dtype="float32") / 255.0
            array = np.clip(array + rng.normal(0, 0.05, array.shape), 0, 1)
            images.append(array)
            labels.append(index)
    return torch.from_numpy(np.stack(images))[:, None, :, :], torch.tensor(labels)


def build_model(torch):
    """LeNet-style classifier over 32x32 grayscale characters."""
    import torch.nn as nn
    return nn.Sequential(
        nn.Conv2d(1, 16, 5), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 5), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(32 * 5 * 5, 128), nn.ReLU(), nn.Linear(128, len(CHARS)),
    )


def main():
    """Train the character CNN and export ONNX."""
    parser = argparse.ArgumentParser(description="Train seg_cnn character classifier (needs PyTorch).")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--out", default="models/ocr/char_cnn.onnx")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch = require_torch()
    import torch.nn as nn
    model = build_model(torch)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    images, labels = render_chars(torch)
    steps = 3 if args.smoke else args.epochs * (len(images) // args.batch)
    for step in range(steps):
        index = torch.randint(0, len(images), (args.batch,))
        optimizer.zero_grad()
        loss = loss_fn(model(images[index]), labels[index])
        loss.backward()
        optimizer.step()
        if step % 20 == 0:
            print(f"step {step} loss {loss.item():.4f}")
    if args.smoke:
        print("Smoke test only (rendered chars, few steps).")
        return
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    torch.onnx.export(model, torch.rand(1, 1, SIZE, SIZE), args.out,
                      input_names=["input"], output_names=["output"],
                      dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}})
    print(f"Exported {args.out}")


if __name__ == "__main__":
    main()