"""Object detectors (people and cars) behind one small interface.

The real detector runs a YOLOv8/YOLO11 ONNX model through ONNX Runtime.
The model runs on the integrated GPU (OpenVINO) or the CPU. A stub detector is provided for the self-test only and never appears in the
selection menu.
"""

import cv2
import numpy as np

from .inference import ModelRunner
from .onnx_backend import letterbox, to_blob, rect_shape

COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]

VEHICLE_CLASSES = {2, 3, 5, 7}  # car, motorcycle, bus, truck


class YoloOnnxDetector:
    """YOLOv8/YOLO11 detector on the best local device (iGPU via OpenVINO or CPU).

    ``prepare`` (resize, pad, colour/scale to a blob) and ``infer`` (model +
    box decoding) are separate so preparation can run in each camera's reader
    thread, in parallel, while the model runs elsewhere.
    """

    def __init__(self, weights, classes=(0, 2), imgsz=640, conf=0.25, iou=0.5, threads=0,
                 device="cpu", precision="f16", concurrency=1, rect=True):
        self.runner = ModelRunner(weights, device=device, threads=threads,
                                  precision=precision, concurrency=concurrency)
        self.classes = sorted(set(int(c) for c in classes))
        self.imgsz = int(imgsz)
        self.conf = float(conf)
        self.iou = float(iou)
        self.rect = bool(rect)
        self.model_hw = self.runner.input_hw(default=self.imgsz)
        self.name = "yolo_onnx"

    @property
    def device(self):
        return self.runner.description

    def target_shape(self, height, width, imgsz=None):
        """Model input (h, w) for a frame of this size."""
        if not self.runner.spatial_dynamic:
            return self.model_hw
        size = int(imgsz or self.imgsz)
        if self.rect:
            return rect_shape(height, width, size)
        return (size, size)

    def prepare(self, frame, imgsz=None):
        """Frame -> blob plus the geometry needed to map boxes back.

        ``imgsz`` overrides the picture size for this frame (per-camera size:
        a wide, crowded camera can use 960 while the others stay at 480).
        """
        height, width = frame.shape[:2]
        padded, scale, (pad_w, pad_h) = letterbox(frame, self.target_shape(height, width, imgsz))
        return {"blob": to_blob(padded), "scale": scale, "pad": (pad_w, pad_h),
                "size": (width, height), "image": padded}

    def infer(self, prepared):
        """Run the model on a prepared frame and return detections."""
        output = self.runner.run(prepared["blob"])
        pad_w, pad_h = prepared["pad"]
        width, height = prepared["size"]
        return self._parse(output, prepared["scale"], pad_w, pad_h, width, height)

    def detect(self, frame):
        """Return detections as a list of {box, conf, cls, class_name}."""
        return self.infer(self.prepare(frame))

    def _parse(self, output, scale, pad_w, pad_h, width, height):
        """Turn raw YOLO output [1, 4+C, N] into filtered, per-class NMS-ed boxes."""
        predictions = output[0]  # [4+C, N]
        if predictions.ndim != 2 or predictions.shape[0] < 5:
            return []
        wanted = [c for c in self.classes if c < predictions.shape[0] - 4]
        if not wanted:
            return []
        class_scores = predictions[4:][wanted]          # [K, N]
        best = class_scores.argmax(axis=0)
        confidences = class_scores[best, np.arange(class_scores.shape[1])]
        mask = confidences >= self.conf
        if not np.any(mask):
            return []
        cx, cy, w, h = predictions[:4, mask]
        confidences = confidences[mask]
        class_ids = np.asarray(wanted)[best[mask]]
        x1 = np.clip((cx - w / 2 - pad_w) / scale, 0, width - 1)
        y1 = np.clip((cy - h / 2 - pad_h) / scale, 0, height - 1)
        x2 = np.clip((cx + w / 2 - pad_w) / scale, 0, width - 1)
        y2 = np.clip((cy + h / 2 - pad_h) / scale, 0, height - 1)
        rects = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1)
        keep = cv2.dnn.NMSBoxesBatched(rects.tolist(), confidences.tolist(), class_ids.tolist(),
                                       self.conf, self.iou)
        results = []
        for index in np.array(keep).flatten().tolist():
            cls = int(class_ids[index])
            results.append({
                "box": [float(x1[index]), float(y1[index]), float(x2[index]), float(y2[index])],
                "conf": float(confidences[index]),
                "cls": cls,
                "class_name": COCO_CLASSES[cls] if cls < len(COCO_CLASSES) else str(cls),
            })
        return results


YoloDetector = YoloOnnxDetector


class StubDetector:
    """Self-test detector: returns scripted boxes, no weights needed."""

    def __init__(self, script=None, **kwargs):
        self.script = script or {}
        self.name = "stub"

    def detect(self, frame):
        """Return boxes scripted for the current frame index (set externally)."""
        return list(self.script.get(getattr(self, "frame_index", 0), []))


def build_detector(entry, config):
    """Create a detector from a registry entry and the effective config."""
    from .registry import weights_path
    path = weights_path(entry)
    if path is None or not path.exists():
        raise FileNotFoundError(
            f"Detector weights missing for '{entry['name']}'. "
            f"Run: python manage_models.py download --model {entry['name']}"
        )
    return YoloOnnxDetector(
        path, classes=config.get("classes", [0, 2]), imgsz=config.get("imgsz", 640),
        conf=config.get("conf", 0.25), iou=config.get("iou", 0.5),
        threads=config.get("threads", 0), device=config.get("device", "cpu"),
        precision=config.get("gpu_precision", "f16"),
        concurrency=config.get("detector_concurrency", 1),
        rect=config.get("rect_inference", True),
    )