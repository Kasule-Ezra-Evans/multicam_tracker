"""Object detectors (people and cars) behind one small interface.

The real detector runs a YOLOv8/YOLO11 ONNX model through ONNX Runtime.
A stub detector is provided for the self-test only and never appears in the
selection menu.
"""

import numpy as np

from .onnx_backend import make_session, input_size, letterbox, to_blob, nms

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
    """YOLOv8/YOLO11 detector running on ONNX Runtime (CPU)."""

    def __init__(self, weights, classes=(0, 2), imgsz=640, conf=0.25, iou=0.5, threads=0):
        self.session = make_session(weights, threads)
        self.input_name = self.session.get_inputs()[0].name
        self.classes = set(int(c) for c in classes)
        self.imgsz = int(imgsz)
        self.conf = float(conf)
        self.iou = float(iou)
        self.model_hw = input_size(self.session, default=self.imgsz)
        self.name = "yolo_onnx"

    def detect(self, frame):
        """Return detections as a list of {box, conf, cls, class_name}."""
        height, width = frame.shape[:2]
        # Honour imgsz for dynamic models; fixed models keep their own size.
        shape = self.session.get_inputs()[0].shape
        target = (self.imgsz, self.imgsz) if isinstance(shape[2], str) else self.model_hw
        padded, scale, (pad_w, pad_h) = letterbox(frame, target)
        blob = to_blob(padded)
        output = self.session.run(None, {self.input_name: blob})[0]
        return self._parse(output, scale, pad_w, pad_h, width, height)

    def _parse(self, output, scale, pad_w, pad_h, width, height):
        """Turn raw YOLO output [1, 4+C, N] into filtered, NMS-ed boxes."""
        predictions = np.squeeze(output, axis=0).T  # [N, 4+C]
        if predictions.ndim != 2 or predictions.shape[1] < 5:
            return []
        boxes_xywh = predictions[:, :4]
        scores_all = predictions[:, 4:]
        results = []
        for cls in sorted(self.classes):
            if cls >= scores_all.shape[1]:
                continue
            scores = scores_all[:, cls]
            mask = scores >= self.conf
            if not np.any(mask):
                continue
            selected = boxes_xywh[mask]
            confidences = scores[mask]
            cx, cy, w, h = selected[:, 0], selected[:, 1], selected[:, 2], selected[:, 3]
            x1 = (cx - w / 2 - pad_w) / scale
            y1 = (cy - h / 2 - pad_h) / scale
            x2 = (cx + w / 2 - pad_w) / scale
            y2 = (cy + h / 2 - pad_h) / scale
            boxes = np.stack([x1, y1, x2, y2], axis=1)
            boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, width - 1)
            boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, height - 1)
            keep = nms(boxes.tolist(), confidences.tolist(), self.conf, self.iou)
            for index in keep:
                results.append({
                    "box": boxes[index].tolist(),
                    "conf": float(confidences[index]),
                    "cls": int(cls),
                    "class_name": COCO_CLASSES[cls] if cls < len(COCO_CLASSES) else str(cls),
                })
        return results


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
        threads=config.get("threads", 0),
    )