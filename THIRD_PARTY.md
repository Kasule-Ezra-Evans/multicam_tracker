# Third-party components and licences

Licences as reported by the packages / model sources. Review each before
redistribution, especially the AGPL-3.0 Ultralytics components.

| Component | Use | Licence |
|---|---|---|
| Ultralytics YOLOv8 / YOLO11 | detector architecture + COCO weights | AGPL-3.0 |
| unileon-robotics/YOLO11-ONNX | YOLO11 ONNX exports | check repo (exports of AGPL Ultralytics models) |
| OSNet (torchreid / deep-person-reid) | Re-ID architecture | MIT |
| anriha/osnet_x0_25_msmt17 | OSNet MSMT17 ONNX weights | check repo (OSNet MIT; MSMT17 dataset terms apply) |
| ml-debi/yolov8-license-plate-detection | plate detector ONNX | check repo |
| ONNX Runtime | inference backend | MIT |
| ONNX | model format / param counting | Apache-2.0 |
| OpenCV (opencv-python) | image/video I/O, geometry | Apache-2.0 |
| NumPy / SciPy / pandas | numerics, Hungarian, tables | BSD-3-Clause |
| RapidOCR (rapidocr-onnxruntime) | PP-OCR ONNX OCR engine | Apache-2.0 |
| PaddleOCR / PP-OCR models | OCR weights (via RapidOCR) | Apache-2.0 |
| ByteTrack / OC-SORT | tracking algorithms (re-implemented here in NumPy) | MIT (original algorithms) |
| py-motmetrics | tracking metrics | MIT |
| FastAPI / Starlette / Pydantic | web backend | MIT |
| Uvicorn | ASGI server | BSD-3-Clause |
| psutil | system sampler | BSD-3-Clause |
| Matplotlib | comparison charts | PSF-based (Matplotlib licence) |
| Pillow | synthetic plate rendering | HPND (MIT-like) |
| lapx / pyclipper / shapely | assignment / OCR geometry helpers | BSD / MIT / BSD |
| PyYAML | config | MIT |
| pytest | tests | MIT |

Datasets (Market-1501, MSMT17, VeRi-776, COCO, plate datasets) have their own
terms; they are NOT included in this package. Obtain them yourself and read
their licences. VeRi-776 is non-commercial, on request.

The toolkit's own code is provided for research; no warranty.

## Fonts

- Inter (Rasmus Andersson) and Fraunces (Undercase Type), SIL Open Font License 1.1, bundled in `web/static/fonts/` from Google Fonts.
- Inconsolata (Raph Levien), SIL Open Font License 1.1.
