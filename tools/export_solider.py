#!/usr/bin/env python3
"""Export a SOLIDER-REID model (Swin, MSMT17) to ONNX for the app (Measurement 18).

SOLIDER-REID (tinyvision/SOLIDER-REID, MIT licence; Chen et al., CVPR 2023) publishes PyTorch weights on
Google Drive. Its 2021 code needs four small fixes to run and export with today's PyTorch; this tool
applies them to a fresh clone and checks the ONNX output against PyTorch at several batch sizes.

  1. torch._six was removed from PyTorch      -> collections.abc (vit_pytorch.py, transformer_layers.py)
  2. mmcv is only used to load ImageNet start weights -> not needed for exporting (swin_transformer.py)
  3. the semantic weight was built with .cuda() and a fixed batch -> built from the input itself
  4. window_reverse turned the batch into a Python int (baked into the ONNX graph) -> reshape with -1

Run it in a separate environment with PyTorch (CPU is fine), NOT the app's:
  git clone --depth 1 https://github.com/tinyvision/SOLIDER-REID.git <code>
  gdown 1C-aIZdFyjFsZX4W4feG-Ex39RU2Qvu3b -O swin_small_msmt17.pth      # Swin-Small, MSMT17
  python tools/export_solider.py --code <code> --arch swin_small --weights swin_small_msmt17.pth \
      --out models/reid/candidates/solider/solider_swin_small_msmt17.onnx
The weights file is loaded with weights_only=True (tensors only: it cannot run code).
On the iGPU the model must run in f32 (registry: gpu_precision f32): OpenVINO's f16 compiler crashes on it.
"""

import argparse
import sys
from pathlib import Path

FIXES = [
    ("model/backbones/vit_pytorch.py", "from torch._six import container_abcs",
     "import collections.abc as container_abcs"),
    ("model/backbones/transformer_layers.py", "from torch._six import container_abcs",
     "import collections.abc as container_abcs"),
    ("model/backbones/swin_transformer.py", "from mmcv.runner import load_checkpoint as _load_checkpoint",
     "_load_checkpoint = None  # mmcv only loads ImageNet start weights; not used for exporting"),
    ("model/backbones/swin_transformer.py", "            w = torch.ones(x.shape[0],1) * self.semantic_weight",
     "            w = torch.ones_like(x[:, 0, 0, :1]) * self.semantic_weight"),
    ("model/backbones/swin_transformer.py", "            semantic_weight = w.cuda()",
     "            semantic_weight = w.to(x.device)"),
    ("model/backbones/swin_transformer.py",
     "        B = int(windows.shape[0] / (H * W / window_size / window_size))\n"
     "        x = windows.view(B, H // window_size, W // window_size, window_size,\n"
     "                         window_size, -1)\n"
     "        x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)",
     "        x = windows.view(-1, H // window_size, W // window_size, window_size,\n"
     "                         window_size, windows.shape[-1])\n"
     "        x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, H, W, x.shape[-1])"),
]


def apply_fixes(code):
    for rel, old, new in FIXES:
        path = Path(code) / rel
        text = path.read_text(encoding="utf-8")
        if new in text:
            continue                       # already fixed
        if old not in text:
            raise SystemExit(f"{rel}: the code changed upstream, the fix does not apply: {old[:60]!r}")
        path.write_text(text.replace(old, new, 1), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--code", required=True, help="clone of tinyvision/SOLIDER-REID")
    parser.add_argument("--arch", default="swin_small", choices=["swin_tiny", "swin_small", "swin_base"])
    parser.add_argument("--weights", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--semantic-weight", type=float, default=0.2, help="as in the authors' test script")
    args = parser.parse_args()

    apply_fixes(args.code)
    sys.path.insert(0, str(Path(args.code).resolve()))
    import numpy as np
    import torch
    from config import cfg
    from model import make_model

    cfg.merge_from_file(str(Path(args.code) / "configs" / "msmt17" / f"{args.arch}.yml"))
    cfg.merge_from_list(["MODEL.PRETRAIN_PATH", "", "MODEL.SEMANTIC_WEIGHT", args.semantic_weight])
    cfg.freeze()
    state = torch.load(args.weights, map_location="cpu", weights_only=True)
    model = make_model(cfg, num_class=state["classifier.weight"].shape[0], camera_num=0, view_num=0,
                       semantic_weight=args.semantic_weight)
    missing, unexpected = model.load_state_dict({k.replace("module.", ""): v for k, v in state.items()},
                                                strict=False)
    if missing or unexpected:
        raise SystemExit(f"weights do not fit: missing={missing[:5]} unexpected={unexpected[:5]}")
    model.eval()

    class Features(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            feat, _ = self.m(x)          # the feature before the BN neck (TEST.NECK_FEAT 'before')
            return feat

    net = Features(model).eval()
    h, w = cfg.INPUT.SIZE_TEST
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(net, torch.randn(2, 3, h, w), str(out), input_names=["images"], output_names=["features"],
                      dynamic_axes={"images": {0: "batch"}, "features": {0: "batch"}}, opset_version=17, dynamo=False)
    try:
        import onnxruntime as ort
    except ImportError:
        print(f"exported {out} (onnxruntime not installed here: check it with the app's environment)")
        return
    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    for batch in (1, 2, 7):              # a baked-in batch size shows up as a large difference
        x = torch.randn(batch, 3, h, w)
        with torch.no_grad():
            ref = net(x).numpy()
        got = session.run(None, {"images": x.numpy()})[0]
        print(f"batch {batch}: max difference PyTorch vs ONNX {float(np.abs(ref - got).max()):.2e}")
    print(f"exported {out}: input {h}x{w}, feature {ref.shape[1]}")


if __name__ == "__main__":
    main()
