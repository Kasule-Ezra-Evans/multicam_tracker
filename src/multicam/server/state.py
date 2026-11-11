"""Workspace state: uploaded cameras, clicked targets, config and model cache.

The workspace is persisted to data/workspace.json so uploads and clicked
targets survive a server restart. Clicking a person or car in a paused video
creates a "target" whose appearance embedding (and plate, for cars) seeds the
matching gallery, so the selected object keeps one global ID across cameras.
"""

import json
import shutil
import threading
import uuid
from pathlib import Path

import cv2
import numpy as np

from ..config import PROJECT_ROOT, load_config, save_yaml, load_yaml
from ..registry import (load_registry, get_model, models_of_type, refresh_status,
                        weights_path)
from ..video import probe_video, frame_at, recording_start
from ..selection import crop_box
from ..detectors import build_detector, VEHICLE_CLASSES
from ..reid import build_reid
from ..plate_detector import build_plate_detector
from ..ocr import build_ocr
from ..plate_pipeline import process_car_crops
from ..pipeline import resolve_reid_name, resolve_model_name, PERSON_ID_START, CAR_ID_START

DATA_DIR = PROJECT_ROOT / "data"
WORKSPACE_PATH = DATA_DIR / "workspace.json"
VIDEO_DIR = DATA_DIR / "videos"
THUMB_DIR = DATA_DIR / "thumbs"
LAST_SELECTION = PROJECT_ROOT / "config" / "last_selection.yaml"


class Workspace:
    """Holds cameras, targets and the effective config, with a model cache."""

    def __init__(self):
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        VIDEO_DIR.mkdir(parents=True, exist_ok=True)
        THUMB_DIR.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.cameras = []
        self.targets = []
        self._component_cache = {}
        self._load()

    # ---------------- persistence ----------------
    def _load(self):
        """Load persisted cameras and targets if present and still valid."""
        if WORKSPACE_PATH.exists():
            data = json.loads(WORKSPACE_PATH.read_text(encoding="utf-8"))
            self.cameras = [c for c in data.get("cameras", []) if Path(c["path"]).exists()]
            camera_ids = {c["id"] for c in self.cameras}
            self.targets = [t for t in data.get("targets", []) if t["camera_id"] in camera_ids]

    def save(self):
        """Persist cameras and targets to disk."""
        with self.lock:
            WORKSPACE_PATH.write_text(json.dumps(
                {"cameras": self.cameras, "targets": self.targets}, indent=2), encoding="utf-8")

    # ---------------- config ----------------
    def effective_config(self, overrides=None):
        """Defaults + saved last_selection + overrides."""
        user = LAST_SELECTION if LAST_SELECTION.exists() else None
        return load_config(user, overrides)

    def save_config(self, partial):
        """Merge a partial config into config/last_selection.yaml."""
        with self.lock:
            current = load_yaml(LAST_SELECTION) if LAST_SELECTION.exists() else {}
            from ..config import deep_merge
            merged = deep_merge(current, partial)
            save_yaml(LAST_SELECTION, merged)
            return self.effective_config()

    # ---------------- cameras ----------------
    def add_camera_file(self, src_path, filename, name=None):
        """Move an already-saved upload into the videos folder and register it."""
        camera_id = uuid.uuid4().hex[:8]
        safe_name = Path(filename).name
        path = VIDEO_DIR / f"{camera_id}_{safe_name}"
        shutil.move(str(src_path), str(path))
        try:
            info = probe_video(path)
        except Exception:
            path.unlink(missing_ok=True)
            raise
        camera = {
            "id": camera_id, "name": name or Path(safe_name).stem,
            "path": str(path), "filename": safe_name,
            "start_offset_seconds": 0.0, "info": info, "external": False,
            **self._start_fields(path),
        }
        with self.lock:
            self.cameras.append(camera)
            self.save()
        return camera

    def add_camera_local(self, local_path, name=None):
        """Register a video already on this computer by path (no upload).

        Ideal for very large files: nothing is transferred or copied, the app
        reads the file in place. Marked external so deleting the camera never
        deletes the user's original file.
        """
        path = Path(local_path).expanduser()
        if not path.exists():
            raise ValueError(f"No file at that path: {path}. Paste the full path to the .mp4 on this computer.")
        info = probe_video(path)  # raises a clear error if it is not a readable video
        camera_id = uuid.uuid4().hex[:8]
        camera = {
            "id": camera_id, "name": name or path.stem,
            "path": str(path), "filename": path.name,
            "start_offset_seconds": 0.0, "info": info, "external": True,
            **self._start_fields(path),
        }
        with self.lock:
            self.cameras.append(camera)
            self.save()
        return camera

    @staticmethod
    def _start_fields(path):
        start = recording_start(path)
        return {"recording_start": start, "recording_start_source": "metadata" if start else None}

    def set_recording_start(self, camera_id, value):
        """Set (ISO text) or clear (None/"") a camera's wall-clock start time."""
        from datetime import datetime
        with self.lock:
            camera = self.get_camera(camera_id)
            if camera is None:
                return None
            if value:
                stamp = datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
                camera["recording_start"] = stamp.isoformat()
                camera["recording_start_source"] = "user"
            else:
                camera.update(self._start_fields(camera["path"]))
            self.save()
            return camera

    def get_camera(self, camera_id):
        """Return one camera or None."""
        return next((c for c in self.cameras if c["id"] == camera_id), None)

    def delete_camera(self, camera_id):
        """Remove a camera and any targets on it; only delete files we own."""
        with self.lock:
            camera = self.get_camera(camera_id)
            if camera:
                if not camera.get("external"):
                    Path(camera["path"]).unlink(missing_ok=True)
                self.cameras = [c for c in self.cameras if c["id"] != camera_id]
                self.targets = [t for t in self.targets if t["camera_id"] != camera_id]
                self.save()
        return camera is not None

    def set_offset(self, camera_id, offset):
        """Set a camera's start offset for timeline alignment."""
        with self.lock:
            camera = self.get_camera(camera_id)
            if camera:
                camera["start_offset_seconds"] = float(offset)
                self.save()
        return camera

    # ---------------- model cache ----------------
    def _cached(self, key, builder):
        """Build a component once and reuse it across requests.

        Keys include every setting that changes the built object (device,
        sizes, thresholds), so a settings change never reuses a stale model.
        The cache is small and is emptied before every analysis run.
        """
        with self.lock:
            if key not in self._component_cache:
                if len(self._component_cache) >= 8:
                    self._component_cache.pop(next(iter(self._component_cache)))
                self._component_cache[key] = builder()
            return self._component_cache[key]

    def release_models(self):
        """Drop cached preview/selection models (frees threads and memory)."""
        with self.lock:
            self._component_cache.clear()
        import gc
        gc.collect()

    def get_detector(self, config):
        """Cached object detector for the current config."""
        registry = load_registry()
        name = resolve_model_name(registry, config.get("detector"), "detector")
        key = ("detector", name, config.get("imgsz"), config.get("conf"), config.get("iou"),
               tuple(config.get("classes", [0, 2])), config.get("device"),
               config.get("rect_inference", True))
        entry = get_model(registry, name, model_type="detector")
        return self._cached(key, lambda: build_detector(entry, config))

    def get_reid(self, config, domain):
        """Cached appearance embedder for a domain."""
        registry = load_registry()
        name = resolve_reid_name(registry, config.get("reid" if domain == "person" else "vehicle_reid", "auto"), domain)
        if not name:
            return None
        size_key = "reid_input_size" if domain == "person" else "vehicle_reid_input_size"
        key = ("reid", domain, name, config.get("device"), str(config.get(size_key)))
        entry = get_model(registry, name, "reid", domain)
        return self._cached(key, lambda: build_reid(entry, config, domain))

    def get_plate_detector(self, config):
        """Cached plate detector, or None when unavailable."""
        registry = load_registry()
        name = resolve_model_name(registry, config.get("plate_detector"), "plate_detector")
        entry = get_model(registry, name, model_type="plate_detector")
        if not entry or refresh_status(entry) != "ready":
            return None
        key = ("plate_detector", name, config.get("device"), config.get("conf"))
        return self._cached(key, lambda: build_plate_detector(entry, config))

    def get_ocr(self, config):
        """Cached OCR engine, or None when unavailable."""
        registry = load_registry()
        name = resolve_model_name(registry, config.get("ocr"), "ocr")
        entry = get_model(registry, name, model_type="ocr")
        if not entry or refresh_status(entry) != "ready":
            return None
        key = ("ocr", name, config.get("paddleocr_mode"))
        def builder():
            try:
                return build_ocr(entry, config)
            except (ImportError, ValueError):
                return None
        return self._cached(key, builder)

    # ---------------- targets ----------------
    def _next_global_id(self, kind):
        """Allocate a global ID in the person or car range."""
        start = PERSON_ID_START if kind == "person" else CAR_ID_START
        existing = [t["global_id"] for t in self.targets if t["kind"] == kind]
        return max(existing, default=start - 1) + 1

    def select_target(self, camera_id, seconds, x, y, kind, config=None):
        """Create a target from a click on a paused video frame.

        Detects objects on the frame, picks the box under the click of the
        requested kind, embeds its appearance and (for cars) reads the plate.
        Returns the target dict (including the embedding used to seed matching).
        """
        config = config or self.effective_config()
        camera = self.get_camera(camera_id)
        if camera is None:
            raise ValueError("Unknown camera. Upload a video first.")
        frame, actual_time, frame_index = frame_at(camera["path"], seconds)
        if frame is None:
            raise ValueError("Could not read a frame at that time.")

        detector = self.get_detector(config)
        detections = detector.detect(frame)
        wanted = (lambda cls: cls == 0) if kind == "person" else (lambda cls: cls in VEHICLE_CLASSES)
        containing = [d for d in detections if wanted(d["cls"])
                      and d["box"][0] <= x <= d["box"][2] and d["box"][1] <= y <= d["box"][3]]
        if containing:
            chosen = max(containing, key=lambda d: d["conf"])
        else:
            # Fall back to the nearest box of the right kind within 60 px.
            nearby = []
            for d in detections:
                if not wanted(d["cls"]):
                    continue
                cx = (d["box"][0] + d["box"][2]) / 2
                cy = (d["box"][1] + d["box"][3]) / 2
                distance = float(np.hypot(cx - x, cy - y))
                if distance < 60:
                    nearby.append((distance, d))
            if not nearby:
                raise ValueError(
                    f"No {kind} found at that click. Pause on a clear frame and click "
                    f"directly on the {kind}, or switch the person/car mode.")
            chosen = min(nearby, key=lambda pair: pair[0])[1]

        box = chosen["box"]
        crop = crop_box(frame, box)
        domain = "person" if kind == "person" else "vehicle"
        reid = self.get_reid(config, domain)
        embedding = reid.embed_track([crop]) if reid is not None else None

        plate_text, plate_info = None, {}
        if kind == "car":
            car_crops = [{"crop": crop}]
            # Sample a few nearby frames to improve the plate read.
            plate_detector = self.get_plate_detector(config)
            ocr = self.get_ocr(config)
            for delta in (-0.4, -0.2, 0.2, 0.4):
                other, _, _ = frame_at(camera["path"], max(0.0, seconds + delta))
                if other is None:
                    continue
                for d in detector.detect(other):
                    if d["cls"] in VEHICLE_CLASSES and _iou(d["box"], box) > 0.3:
                        car_crops.append({"crop": crop_box(other, d["box"])})
                        break
            plate_info = process_car_crops(car_crops, plate_detector, ocr, config)
            if plate_info.get("confident"):
                plate_text = plate_info["corrected_text"]

        global_id = self._next_global_id(kind)
        target_id = uuid.uuid4().hex[:10]
        thumb_path = THUMB_DIR / f"{target_id}.jpg"
        cv2.imwrite(str(thumb_path), crop)
        target = {
            "id": target_id, "global_id": global_id, "kind": kind,
            "camera_id": camera_id, "time": round(float(actual_time), 3),
            "frame_index": frame_index, "box": [round(float(v), 1) for v in box],
            "embedding": embedding.tolist() if embedding is not None else None,
            "plate": plate_text, "plate_confidence": plate_info.get("confidence", 0.0),
            "class_name": chosen["class_name"], "conf": round(float(chosen["conf"]), 3),
        }
        with self.lock:
            self.targets.append(target)
            self.save()
        return target

    def delete_target(self, target_id):
        """Remove a clicked target and its thumbnail."""
        with self.lock:
            target = next((t for t in self.targets if t["id"] == target_id), None)
            if target:
                (THUMB_DIR / f"{target_id}.jpg").unlink(missing_ok=True)
                self.targets = [t for t in self.targets if t["id"] != target_id]
                self.save()
        return target is not None

    def public_target(self, target):
        """Target metadata for the UI (without the large embedding array)."""
        return {key: value for key, value in target.items() if key != "embedding"}


def _iou(a, b):
    """IoU of two boxes, used to follow a clicked car across nearby frames."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0