# Third-party components and licences

Licences as reported by the packages / model sources. Review each before
redistribution, especially the AGPL-3.0 Ultralytics components.

| Component | Use | Licence |
|---|---|---|
| Ultralytics YOLOv8 / YOLO11 | detector architecture + COCO weights | AGPL-3.0 |
| unileon-robotics/YOLO11-ONNX | YOLO11 ONNX exports | check repo (exports of AGPL Ultralytics models) |
| OSNet (torchreid / deep-person-reid) | Re-ID architecture; `training/osnet/osnet.py` and `osnet_ain.py` are vendored copies (weight downloader disabled) | MIT |
| kaiyangzhou/osnet (Hugging Face, OSNet author) | OSNet / OSNet-AIN / OSNet-IBN MSMT17 checkpoints, exported to ONNX with `training/export_osnet.py` | MIT (MSMT17 dataset terms apply) |
| anriha/osnet_x0_25_msmt17 | OSNet MSMT17 ONNX weights | check repo (OSNet MIT; MSMT17 dataset terms apply) |
| Intel Open Model Zoo person-reidentification-retail-0277/0286/0287/0288 | Re-ID models (OpenVINO IR) | Apache-2.0 |
| ONNX Runtime | inference backend | MIT |
| PyTorch / torchvision | training only (Colab / Kaggle), not needed to run the app | BSD-3-Clause |
| ONNX | model format / param counting | Apache-2.0 |
| OpenCV (opencv-python) | image/video I/O, geometry | Apache-2.0 |
| NumPy / SciPy / pandas | numerics, Hungarian, tables | BSD-3-Clause |
| ByteTrack / OC-SORT | tracking algorithms (re-implemented here in NumPy) | MIT (original algorithms) |
| py-motmetrics | tracking metrics | MIT |
| FastAPI / Starlette / Pydantic | web backend | MIT |
| Uvicorn | ASGI server | BSD-3-Clause |
| psutil | system sampler | BSD-3-Clause |
| Matplotlib | comparison charts | PSF-based (Matplotlib licence) |
| lapx | assignment helper | BSD |
| PyYAML | config | MIT |
| pytest | tests | MIT |

Datasets (Market-1501, MSMT17, COCO) have their own terms; they are NOT
included in this package. Obtain them yourself and read their licences.
Tracklets cut from your own footage (`datasets/`) are personal data: they stay
local and are git-ignored.

The toolkit's own code is provided for research; no warranty.

## Fonts

- Inter (Rasmus Andersson) and Fraunces (Undercase Type), SIL Open Font License 1.1, bundled in `web/static/fonts/` from Google Fonts.
- Inconsolata (Raph Levien), SIL Open Font License 1.1.
