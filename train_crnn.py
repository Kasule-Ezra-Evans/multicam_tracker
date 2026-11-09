#!/usr/bin/env python3
"""Train a CRNN (CNN + BiLSTM + CTC) plate reader and export it to ONNX.

REQUIRES PYTORCH. On machines where PyTorch is blocked (e.g. Smart App Control)
or absent, run this on a free GPU (Google Colab / Kaggle), then bring the ONNX
back with: python manage_models.py add --type ocr --name my_crnn --engine crnn --weights crnn.onnx

Data: a folder with images/ and labels.csv (filename,text), e.g. from
make_synthetic_plates.py, or your own real labelled plate crops.

Usage:
  python train_crnn.py --data data/synthetic_plates --epochs 20 --out models/ocr/crnn.onnx
  python train_crnn.py --smoke     # a few iterations on dummy data (needs torch)
"""

import argparse
import csv
import sys
from pathlib import Path

CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
BLANK = 0
IMG_H, IMG_W = 32, 128


def require_torch():
    """Import torch or exit with a clear instruction."""
    try:
        import torch  # noqa: F401
        return torch
    except ImportError:
        print("PyTorch is required for training but is not available here.\n"
              "Run this script on a torch machine (e.g. Colab), then add the exported\n"
              "ONNX with: python manage_models.py add --type ocr --name my_crnn --engine crnn --weights <file>")
        sys.exit(1)


def build_model(torch, num_classes):
    """A small CRNN: conv backbone -> BiLSTM -> linear classifier."""
    import torch.nn as nn

    class CRNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.cnn = nn.Sequential(
                nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
                nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
                nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d((1, None)),
            )
            self.rnn = nn.LSTM(128, 128, bidirectional=True, batch_first=True)
            self.fc = nn.Linear(256, num_classes)

        def forward(self, x):
            features = self.cnn(x).squeeze(2).permute(0, 2, 1)  # [B, W, C]
            sequence, _ = self.rnn(features)
            return self.fc(sequence).log_softmax(2)  # [B, T, classes] for CTC

    return CRNN()


def encode(text):
    """Text -> label indices (1-based; 0 is CTC blank)."""
    return [CHARS.index(c) + 1 for c in text if c in CHARS]


def load_batch(torch, data, index_batch):
    """Load a batch of grayscale plate images and CTC targets."""
    import cv2
    import numpy as np
    images, targets, lengths = [], [], []
    rows = list(csv.DictReader(open(Path(data) / "labels.csv", encoding="utf-8")))
    for index in index_batch:
        row = rows[index % len(rows)]
        image = cv2.imread(str(Path(data) / "images" / row["filename"]), cv2.IMREAD_GRAYSCALE)
        image = cv2.resize(image, (IMG_W, IMG_H)).astype("float32") / 255.0
        images.append(image)
        labels = encode(row["text"])
        targets.extend(labels)
        lengths.append(len(labels))
    tensor = torch.from_numpy(np.stack(images))[:, None, :, :]
    return tensor, torch.tensor(targets, dtype=torch.long), torch.tensor(lengths, dtype=torch.long)


def main():
    """Train the CRNN with CTC loss and export to ONNX."""
    parser = argparse.ArgumentParser(description="Train a CRNN plate reader (needs PyTorch).")
    parser.add_argument("--data", default="data/synthetic_plates")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--out", default="models/ocr/crnn.onnx")
    parser.add_argument("--smoke", action="store_true", help="a few iterations on dummy data")
    args = parser.parse_args()
    torch = require_torch()
    import torch.nn as nn

    model = build_model(torch, len(CHARS) + 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    ctc = nn.CTCLoss(blank=BLANK, zero_infinity=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    if args.smoke:
        rows = 8
        dummy = torch.rand(args.batch, 1, IMG_H, IMG_W)
        targets = torch.randint(1, len(CHARS) + 1, (args.batch * 7,))
        input_lengths = torch.full((args.batch,), IMG_W // 4, dtype=torch.long)
        target_lengths = torch.full((args.batch,), 7, dtype=torch.long)
        for step in range(3):
            optimizer.zero_grad()
            loss = ctc(model(dummy).permute(1, 0, 2), targets, input_lengths, target_lengths)
            loss.backward()
            optimizer.step()
            print(f"smoke step {step} loss {loss.item():.4f}")
        print("Smoke test only (dummy data). No real training performed.")
        return

    rows = list(csv.DictReader(open(Path(args.data) / "labels.csv", encoding="utf-8")))
    for epoch in range(args.epochs):
        total = 0.0
        for start in range(0, len(rows), args.batch):
            indices = list(range(start, min(start + args.batch, len(rows))))
            images, targets, target_lengths = load_batch(torch, args.data, indices)
            images = images.to(device)
            optimizer.zero_grad()
            logits = model(images).permute(1, 0, 2)  # [T, B, C]
            input_lengths = torch.full((images.size(0),), logits.size(0), dtype=torch.long)
            loss = ctc(logits, targets, input_lengths, target_lengths)
            loss.backward()
            optimizer.step()
            total += loss.item()
        print(f"epoch {epoch + 1}/{args.epochs} loss {total / max(1, len(rows) // args.batch):.4f}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    model.eval().cpu()
    torch.onnx.export(model, torch.rand(1, 1, IMG_H, IMG_W), args.out,
                      input_names=["input"], output_names=["output"],
                      dynamic_axes={"input": {0: "batch"}, "output": {1: "batch"}})
    print(f"Exported {args.out}. Add it with: python manage_models.py add --type ocr --name my_crnn --engine crnn --weights {args.out}")


if __name__ == "__main__":
    main()