#!/usr/bin/env python3
"""Export an OSNet Re-ID checkpoint (.pth) to ONNX for the app.

Works for the author's public checkpoints (torchreid model zoo) AND for the
checkpoints our own training produces in step 4, so the app always runs a
model through the same path: PyTorch for training -> ONNX -> OpenVINO /
ONNX Runtime on the laptop.

The classifier layer (one output per training identity) is only needed while
training; the app uses the 512-number appearance vector before it, so the
classifier weights are dropped here.

Needs PyTorch (training environment only, not the app):
  python training/export_osnet.py --arch osnet_ain_x1_0 --weights ckpt.pth --out models/reid/x.onnx
"""

import argparse
import sys
from collections import OrderedDict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "osnet"))


def build(arch, num_classes=1, loss="softmax"):
    import osnet
    import osnet_ain
    for module in (osnet, osnet_ain):
        if hasattr(module, arch):
            return getattr(module, arch)(num_classes=num_classes, pretrained=False, loss=loss)
    raise SystemExit(f"Unknown architecture {arch}")


def load_weights(model, path):
    import torch
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)  # tensors only: cannot run code
    state = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    cleaned = OrderedDict()
    for key, value in state.items():
        key = key[7:] if key.startswith("module.") else key
        if key.startswith("classifier."):
            continue  # training-only layer (one output per training identity)
        cleaned[key] = value
    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    missing = [k for k in missing if not k.startswith("classifier.")]
    if missing or unexpected:
        raise SystemExit(f"Weights do not fit {path}: missing={missing[:5]} unexpected={unexpected[:5]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arch", required=True, help="e.g. osnet_ain_x1_0, osnet_x1_0, osnet_ibn_x1_0")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=128)
    args = parser.parse_args()

    import torch
    model = build(args.arch)
    load_weights(model, args.weights)
    model.eval()
    dummy = torch.randn(2, 3, args.height, args.width)
    with torch.no_grad():
        features = model(dummy)
    print(f"{args.arch}: output {tuple(features.shape)}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, dummy, str(out), input_names=["images"], output_names=["features"],
                      dynamic_axes={"images": {0: "batch"}, "features": {0: "batch"}}, opset_version=17,
                      dynamo=False)
    print(f"Saved {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
