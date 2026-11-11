"""Licence-plate detector behind a small interface.

The real detector is a YOLO model fine-tuned on plates (single class), run on
ONNX Runtime. It is applied only to selected car crops, never whole frames.
"""

from .detectors import YoloOnnxDetector
from .registry import weights_path


class PlateDetector:
    """Detect plate boxes inside a car crop."""

    def __init__(self, weights, conf=0.25, iou=0.45, threads=0, device="cpu", precision="f16"):
        self.detector = YoloOnnxDetector(weights, classes=[0], imgsz=640,
                                         conf=conf, iou=iou, threads=threads,
                                         device=device, precision=precision)
        self.name = "plate_yolo"

    def detect_plates(self, car_crop):
        """Return plate detections [{box, conf}] in car-crop coordinates."""
        if car_crop is None or car_crop.size == 0:
            return []
        detections = self.detector.detect(car_crop)
        return [{"box": d["box"], "conf": d["conf"]} for d in detections]


class StubPlateDetector:
    """Self-test plate detector: returns a scripted box (no weights)."""

    def __init__(self, box=None, **kwargs):
        self.box = box
        self.name = "stub"

    def detect_plates(self, car_crop):
        """Return one plate box covering the lower middle of the crop."""
        if car_crop is None or car_crop.size == 0:
            return []
        height, width = car_crop.shape[:2]
        box = self.box or [width * 0.25, height * 0.6, width * 0.75, height * 0.9]
        return [{"box": box, "conf": 0.99}]


def build_plate_detector(entry, config):
    """Create a plate detector from a registry entry."""
    path = weights_path(entry)
    if path is None or not path.exists():
        raise FileNotFoundError(
            f"Plate-detector weights missing for '{entry['name']}'. "
            f"Run: python manage_models.py download --model {entry['name']} "
            f"or train one with train_plate_detector.py"
        )
    return PlateDetector(path, conf=config.get("conf", 0.25),
                         threads=config.get("reid_threads", config.get("threads", 0)),
                         device=config.get("device", "cpu"),
                         precision=config.get("gpu_precision", "f16"))