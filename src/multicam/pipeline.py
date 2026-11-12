"""The multi-camera tracking pipeline (staged, laptop-optimised).

Stages and the threads they run on:

  camera readers (1 thread per camera)   decode (iGPU hardware decoder when
                                         available) -> optional frame
                                         preprocessing -> motion score ->
                                         detector resize/blob
  detector workers (small pool)          model inference on the iGPU (OpenVINO)
                                         or CPU (ONNX Runtime); idle frames of
                                         empty scenes are skipped (motion gate)
  analysis thread (1)                    per-camera tracking, crop keeping,
                                         gallery matching - in global timestamp
                                         order so identities stay consistent
  Re-ID worker (1)                       person embeddings batched across all
                                         ready tracks; car embedding + plate/OCR
  log writer (1)                         CSV rows, embeddings, thumbnails,
                                         progress.json

The analysis thread only does light bookkeeping; every heavy step runs in
parallel elsewhere, with bounded queues so memory stays flat on long runs.
People are matched by whole-body Re-ID; cars by plate text first and vehicle
appearance second. User-clicked targets seed the galleries.
"""

import queue
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .accel import (cpu_topology, compute_core_budget, configure_opencv_threads,
                    hardware_summary, normalize_device, resolve_device)
from .config import load_yaml, PROJECT_ROOT
from .detectors import build_detector, StubDetector, YoloOnnxDetector, COCO_CLASSES, VEHICLE_CLASSES
from .trackers import build_tracker
from .reid import build_reid, embed_tracks
from .plate_detector import build_plate_detector
from .ocr import build_ocr
from .selection import CropKeeper, crop_box
from .preprocessing import apply_preprocessing
from .matching import Gallery, link_car
from .plate_pipeline import process_car_crops
from .video import CameraReader, FrameFeed, MotionGate, merge_feeds
from .runlog import RunLogger, STAGES
from .appearance import clothing_colors
from .sampler import SystemSampler
from .manifest import build_manifest, write_manifest, set_seeds
from .registry import load_registry, get_model, models_of_type, refresh_status, weights_path
from .placement import plan as plan_placement, accelerators
from .onnx_backend import rect_shape

PERSON_ID_START = 1
CAR_ID_START = 1_000_000

# Preference order when a model setting is "auto".
AUTO_PREFERENCE = {
    "plate_detector": ["plate_yolov8n"],
    "ocr": ["paddleocr", "crnn", "seg_cnn"],
    "tracker": ["bytetrack", "ocsort"],
    "detector": ["yolo11n", "yolo11s"],
}


def resolve_camera_workers(requested, camera_count, physical_cores, accelerated=False):
    """How many detector calls may be in flight at once.

    On the iGPU a few concurrent requests keep the GPU busy while the CPU
    prepares the next frames. On the CPU, one single-threaded call per worker
    with a budget that respects slow efficient cores.
    """
    if camera_count <= 1 and not accelerated:
        return 1
    try:
        requested = int(requested or 0)
    except (TypeError, ValueError):
        requested = 0
    if requested > 0:
        return max(1, min(16, requested))
    if accelerated:
        return 2  # measured best on an Intel iGPU (LATENCY mode, 2 callers)
    return max(1, min(camera_count, physical_cores - 2, 6))


def resolve_reid_name(registry, name, domain):
    """Resolve 'auto' to the best ready Re-ID model, or return the name/None."""
    if name == "none":
        return None
    if name not in (None, "auto"):
        return name
    if domain == "person":
        preference = ["osnet_ain_x0_5", "osnet_x0_5", "osnet_x0_25", "histogram_person"]
    else:
        preference = ["osnet_x0_5_vehicle", "vehicle_reid_0001", "osnet_x0_25_vehicle",
                      "histogram_vehicle"]
    for candidate in preference:
        entry = get_model(registry, candidate, model_type="reid", domain=domain)
        if entry and refresh_status(entry) == "ready":
            return candidate
    return None


def resolve_model_name(registry, name, model_type):
    """Resolve 'auto' (or empty) for detector/tracker/plate_detector/ocr.

    Previously 'auto' was looked up literally, found nothing, and the plate
    stage silently switched itself off.
    """
    if name not in (None, "", "auto"):
        return name
    preference = AUTO_PREFERENCE.get(model_type, [])
    for candidate in preference:
        entry = get_model(registry, candidate, model_type=model_type)
        if entry and (model_type == "tracker" or refresh_status(entry) == "ready"):
            return candidate
    for entry in models_of_type(registry, model_type):
        if model_type == "tracker" or refresh_status(entry) == "ready":
            return entry["name"]
    return preference[0] if preference else None


class ReidWorker:
    """Background appearance/plate work so the analysis thread never blocks.

    Jobs are processed strictly in submission order. Person jobs waiting in the
    queue are embedded together in one model call (crops of all their tracks).

    Reproducibility: the pipeline applies each job's result at a FIXED analysis
    step (submission step + ``reid_apply_lag_frames``), waiting for it if it is
    not ready yet. Results therefore never depend on how fast the worker or the
    device happened to be: the same video + settings give the same identities
    every run. ``async_mode=False`` runs jobs on the caller's thread at
    submission (same results, no overlap; useful for debugging).
    """

    def __init__(self, pipeline, async_mode=True, max_tracks_per_batch=48):
        self.pipeline = pipeline
        self.async_mode = bool(async_mode)
        self.max_tracks = max(1, int(max_tracks_per_batch))
        self.inbox = queue.Queue()
        self.submitted = 0
        self.completed = 0
        self.error = None
        self._thread = None
        if self.async_mode:
            self._thread = threading.Thread(target=self._loop, name="reid-worker", daemon=True)
            self._thread.start()

    def submit(self, job):
        job["submitted"] = time.perf_counter()
        job["done"] = threading.Event()
        self.submitted += 1
        if self.async_mode:
            self.inbox.put(job)
        else:
            self._run([job])

    def backlog(self):
        return self.submitted - self.completed

    def wait(self, job, timeout=600):
        """Block until a job is finished (it may already be)."""
        if not job["done"].wait(timeout):
            job.setdefault("error", "Re-ID worker timed out")

    def _loop(self):
        while True:
            job = self.inbox.get()
            if job is None:
                return
            jobs = [job]
            tracks = len(job.get("tracks", [])) or 1
            stop = False
            while tracks < self.max_tracks:
                try:
                    extra = self.inbox.get_nowait()
                except queue.Empty:
                    break
                if extra is None:
                    stop = True
                    break
                jobs.append(extra)
                tracks += len(extra.get("tracks", [])) or 1
            self._run(jobs)
            if stop:
                return

    def _run(self, jobs):
        try:
            self._process(jobs)
        except Exception as error:
            self.error = error
            for item in jobs:
                item.setdefault("error", str(error))
        for item in jobs:
            item["total_ms"] = (time.perf_counter() - item["submitted"]) * 1000.0
            self.completed += 1
            item["done"].set()

    def _process(self, jobs):
        pipeline = self.pipeline
        start_all = time.perf_counter()
        for job in jobs:
            job["queued_ms"] = (start_all - job["submitted"]) * 1000.0
            for key in ("person_reid_ms", "vehicle_reid_ms", "plate_detect_ms", "ocr_ms"):
                job[key] = 0.0
        person_jobs = [j for j in jobs if j["kind"] == "person"]
        if person_jobs:
            groups = [g for j in person_jobs for g in j["groups"]]
            start = time.perf_counter()
            embeddings = embed_tracks(pipeline.person_reid, groups)
            elapsed = (time.perf_counter() - start) * 1000.0
            position = 0
            total = max(1, len(groups))
            for job in person_jobs:
                count = len(job["groups"])
                job["embeddings"] = embeddings[position:position + count]
                job["colors"] = [clothing_colors(g[0]) if g else ("", "") for g in job["groups"]]
                position += count
                job["person_reid_ms"] = elapsed * count / total
        car_jobs = [j for j in jobs if j["kind"] == "car"]
        if car_jobs:
            start = time.perf_counter()
            embeddings = embed_tracks(pipeline.vehicle_reid, [[c["crop"] for c in j["crops"]] for j in car_jobs])
            elapsed = (time.perf_counter() - start) * 1000.0
            for job, embedding in zip(car_jobs, embeddings):
                job["embedding"] = embedding
                job["colors"] = clothing_colors(job["crops"][0]["crop"], True) if job["crops"] else ("", "")
                job["vehicle_reid_ms"] = elapsed / len(car_jobs)
                timings = {}
                job["plate"] = process_car_crops(job["crops"], pipeline.plate_detector, pipeline.ocr,
                                                 pipeline.config, pipeline.plate_patterns,
                                                 timings=timings)
                job["plate_detect_ms"] = timings.get("plate_detect_ms", 0.0)
                job["ocr_ms"] = timings.get("ocr_ms", 0.0)

    def close(self):
        if self.async_mode and self._thread is not None:
            self.inbox.put(None)
            self._thread.join(timeout=30)


class Pipeline:
    """Run detection, tracking and cross-camera matching over several videos."""

    def __init__(self, config, cameras, targets=None, run_dir=None, registry=None,
                 components=None, progress=None, cancel_event=None, analysis_name=None,
                 pause_event=None):
        self.config = dict(config)
        self.config["device"] = normalize_device(self.config.get("device", "auto"))
        self.cameras = cameras
        self.targets = targets or []
        self.run_dir = Path(run_dir) if run_dir else PROJECT_ROOT / "runs" / time.strftime("%Y%m%d_%H%M%S")
        self.registry = registry or load_registry()
        self.components = components or {}  # stub overrides for the self-test
        self.progress = progress
        self.cancel_event = cancel_event
        self.pause_event = pause_event  # set = paused (see _wait_if_paused)
        self.paused_seconds = 0.0
        self.analysis_name = analysis_name
        # Live view follows only the people/cars the user selected.
        self.target_gids = {t.get("global_id") for t in (targets or []) if t.get("global_id") is not None}
        self._target_seen = {}   # camera -> (wall time, global time) of the last sighting
        self.mode = config.get("mode", "benchmark")
        self.topology = cpu_topology()
        self.cpu_cores = self.topology["physical"]
        self._resolve_budget()
        self.show_trails = False
        self.step = 0
        self.processed = 0
        self.camera_steps = {}  # camera_id -> processed frames of that camera
        self.active = {}        # camera_id -> {track_id: track_state}
        self.trackers = {}
        self.logger = None
        self._build_components()

    # ---------------- resource budget ----------------
    def _resolve_budget(self):
        """Decide devices, worker counts and thread counts for this machine."""
        config = self.config
        cameras = max(1, len(self.cameras))
        budget = compute_core_budget()
        self.core_budget = budget
        # Provisional; finalised once the planner has chosen the detector device.
        self.accelerated = bool(accelerators()) and config["device"] != "cpu"
        self.camera_workers = resolve_camera_workers(config.get("camera_workers", 0), cameras,
                                                     budget, self.accelerated)
        configured = int(config.get("threads", 0) or 0)
        if configured > 0:
            self.detector_threads = configured
        else:
            self.detector_threads = 1 if self.camera_workers > 1 else max(1, budget - 2)
        self.reid_threads = max(1, min(4, budget // 3)) if configured <= 0 else configured
        self.ocr_threads = 1 if configured <= 0 else configured
        self.opencv_threads = int(config.get("opencv_threads", 0) or 0) or 2
        decoder = int(config.get("decoder_threads", 0) or 0)
        self.decoder_threads = decoder if decoder > 0 else max(1, min(4, budget // cameras))

    # ---------------- component setup ----------------
    def _component_config(self, **extra):
        config = dict(self.config)
        config.update(extra)
        return config

    def _build_components(self):
        """Create detector, trackers, embedders, plate detector and OCR."""
        config = self.config
        registry = self.registry
        for entry in registry["models"].values():
            refresh_status(entry)
        self.detector_name = resolve_model_name(registry, config.get("detector"), "detector")
        self.tracker_name = resolve_model_name(registry, config.get("tracker"), "tracker")
        self.plate_detector_name = resolve_model_name(registry, config.get("plate_detector"), "plate_detector")
        self.ocr_name = resolve_model_name(registry, config.get("ocr"), "ocr")
        self.placement = self._plan_devices()

        if "detector" in self.components:
            self.detector = self.components["detector"]
        else:
            entry = get_model(registry, self.detector_name, model_type="detector")
            if entry is None:
                raise ValueError(f"Unknown detector '{self.detector_name}'.")
            self.detector = build_detector(entry, self._component_config(
                threads=self.detector_threads, device=self._device_for("detector")))

        # Worker count follows where the detector really ended up.
        detector_device = getattr(self.detector, "device", "cpu") or "cpu"
        self.accelerated = not detector_device.endswith("CPU") and detector_device != "cpu"
        if int(self.config.get("camera_workers", 0) or 0) <= 0:
            self.camera_workers = resolve_camera_workers(0, len(self.cameras), self.core_budget,
                                                         self.accelerated)
        # Only the built-in ONNX detector is known to support concurrent calls.
        if not isinstance(self.detector, YoloOnnxDetector):
            self.camera_workers = 1

        for camera in self.cameras:
            self.trackers[camera["id"]] = self.components.get(
                "tracker_factory", lambda: build_tracker(self.tracker_name, config))()
            self.active[camera["id"]] = {}
            self.camera_steps[camera["id"]] = 0

        person_name = resolve_reid_name(registry, config.get("reid", "auto"), "person")
        vehicle_name = resolve_reid_name(registry, config.get("vehicle_reid", "auto"), "vehicle")
        reid_config = self._component_config(reid_threads=self.reid_threads)
        self.person_reid = self.components.get("person_reid")
        if self.person_reid is None and person_name:
            self.person_reid = build_reid(get_model(registry, person_name, "reid", "person"),
                                          dict(reid_config, device=self._device_for("person_reid")), "person")
        wants_vehicles = any(int(c) in VEHICLE_CLASSES for c in config.get("classes", [0, 2]))
        self.vehicle_reid = self.components.get("vehicle_reid")
        if self.vehicle_reid is None and vehicle_name and wants_vehicles and config.get("car_linking") != "plate":
            self.vehicle_reid = build_reid(get_model(registry, vehicle_name, "reid", "vehicle"),
                                           dict(reid_config, device=self._device_for("vehicle_reid")), "vehicle")
        self.person_reid_name = person_name
        self.vehicle_reid_name = vehicle_name if self.vehicle_reid is not None else None

        plate_stage_enabled = bool(config.get("plate_stage_enabled", True)) and wants_vehicles
        self.plate_detector = self.components.get("plate_detector") if plate_stage_enabled else None
        if plate_stage_enabled and self.plate_detector is None:
            entry = get_model(registry, self.plate_detector_name, model_type="plate_detector")
            if entry and refresh_status(entry) == "ready":
                try:
                    self.plate_detector = build_plate_detector(
                        entry, dict(reid_config, device=self._device_for("plate_detector")))
                except FileNotFoundError:
                    self.plate_detector = None
        self.ocr = self.components.get("ocr") if plate_stage_enabled else None
        if self.ocr is None and self.plate_detector is not None:
            entry = get_model(registry, self.ocr_name, model_type="ocr")
            if entry and refresh_status(entry) == "ready":
                try:
                    self.ocr = build_ocr(entry, self._component_config(ocr_threads=self.ocr_threads))
                except (ImportError, ValueError):
                    self.ocr = None

        formats = load_yaml(PROJECT_ROOT / "config" / "plate_formats.yaml")
        self.plate_patterns = [f["pattern"] for f in formats.get("formats", [])]
        self.look_alikes = [tuple(p) for p in formats.get("look_alikes", [])]

        self.person_gallery = Gallery(
            config.get("match_threshold", 0.4), config.get("margin_threshold", 0.05),
            config.get("embeddings_per_id", 5), config.get("gallery_ttl_seconds", 1800),
            object_class="person", id_start=PERSON_ID_START)
        self.car_gallery = Gallery(
            config.get("vehicle_match_threshold", 0.3), config.get("margin_threshold", 0.05),
            config.get("embeddings_per_id", 5), config.get("gallery_ttl_seconds", 1800),
            object_class="car", id_start=CAR_ID_START)
        # Track expiry is counted in frames OF THAT CAMERA (it used to be counted
        # in merged steps across all cameras, i.e. 7x too short with 7 cameras).
        self.buffer_steps = max(1, int(round(config.get("track_buffer_seconds", 2.0)
                                             * config.get("process_fps", 10))))
        self._seed_targets()

    def _status(self, message):
        """Short status for the UI while the run prepares (e.g. first-time device tests)."""
        self.status_message = message
        if self.progress:
            self._report(0, 1, info={"message": message})

    def _device_for(self, role):
        """Device name for build_* configs: cpu | gpu | npu."""
        device = (self.placement.get("devices") or {}).get(role, "CPU")
        return "cpu" if device == "CPU" else ("npu" if device == "NPU" else "gpu")

    def _plan_devices(self):
        """Choose CPU / iGPU / NPU for each model (see placement.py).

        device=auto  measure and assign automatically (default; NPU only if present)
        device=cpu   everything on the CPU (for "how much do accelerators help" tests)
        device=gpu/npu  every model on that accelerator when present (experiments)
        """
        config = self.config
        registry = self.registry
        mode = config["device"]
        roles = {}
        process_fps = float(config.get("process_fps", 10))
        wants_vehicles = any(int(c) in VEHICLE_CLASSES for c in config.get("classes", [0, 2]))
        height, width = 1080, 1920
        for camera in self.cameras:
            try:
                info = camera.get("info") or __import__("multicam.video", fromlist=["probe_video"]).probe_video(camera["path"])
                height, width = int(info["height"]), int(info["width"])
                break
            except Exception:
                continue
        imgsz = int(config.get("imgsz", 640))

        def add(role, entry, shape, calls_per_second):
            if not entry or refresh_status(entry) != "ready":
                return
            if entry.get("backend", "onnx") not in ("onnx", "openvino_ir"):
                return
            path = weights_path(entry)
            if path is not None and path.exists():
                roles[role] = {"path": path, "shape": shape, "calls_per_second": calls_per_second}

        if "detector" not in self.components:
            shape = rect_shape(height, width, imgsz) if config.get("rect_inference", True) else (imgsz, imgsz)
            add("detector", get_model(registry, self.detector_name, model_type="detector"),
                [1, 3, *shape], process_fps * max(1, len(self.cameras)))
        person = resolve_reid_name(registry, config.get("reid", "auto"), "person")
        if "person_reid" not in self.components and person:
            add("person_reid", get_model(registry, person, "reid", "person"), [8, 3, 256, 128], 2.0)
        vehicle = resolve_reid_name(registry, config.get("vehicle_reid", "auto"), "vehicle")
        if "vehicle_reid" not in self.components and vehicle and wants_vehicles:
            add("vehicle_reid", get_model(registry, vehicle, "reid", "vehicle"), [8, 3, 256, 128], 0.5)
        if "plate_detector" not in self.components and wants_vehicles and config.get("plate_stage_enabled", True):
            add("plate_detector", get_model(registry, self.plate_detector_name, model_type="plate_detector"),
                [1, 3, 640, 640], 1.0)
        if not roles:
            return {"mode": mode, "devices": {}, "timings_ms": {}, "busy": {}}
        available = accelerators()
        if mode == "cpu" or not available:
            return {"mode": mode, "devices": {r: "CPU" for r in roles}, "timings_ms": {}, "busy": {},
                    "accelerators": available}
        if mode in ("gpu", "npu"):
            wanted = next((d for d in available if d.startswith(mode.upper())), None) or "CPU"
            return {"mode": mode, "devices": {r: wanted for r in roles}, "timings_ms": {}, "busy": {},
                    "accelerators": available}
        result = plan_placement(roles, progress=self._status)
        result["mode"] = "auto"
        result["accelerators"] = available
        return result

    def _seed_targets(self):
        """Pre-load galleries with the people and cars the user clicked."""
        for target in self.targets:
            embedding = np.asarray(target["embedding"], dtype=np.float32) if target.get("embedding") else None
            if target["kind"] == "person":
                self.person_gallery.seed(embedding, now=0.0, global_id=target["global_id"],
                                         camera_id=target.get("camera_id"))
            else:
                self.car_gallery.seed(embedding, now=0.0, global_id=target["global_id"],
                                      plate=target.get("plate") or None,
                                      camera_id=target.get("camera_id"))

    def _model_entries(self):
        """Registry entries actually used, for the manifest."""
        used = []
        names = [(self.detector_name, "detector", None),
                 (self.tracker_name, "tracker", None),
                 (self.person_reid_name, "reid", "person"),
                 (self.vehicle_reid_name, "reid", "vehicle")]
        if self.plate_detector is not None:
            names.append((self.plate_detector_name, "plate_detector", None))
        if self.ocr is not None:
            names.append((self.ocr_name, "ocr", None))
        for name, kind, domain in names:
            if not name:
                continue
            entry = get_model(self.registry, name, model_type=kind, domain=domain)
            if entry:
                used.append(entry)
        return used

    def _execution_info(self):
        def where(component):
            return getattr(component, "device", None) if component is not None else None
        return {
            "device_requested": self.config["device"],
            "placement": (self.placement or {}).get("devices"),
            "placement_timings_ms": (self.placement or {}).get("timings_ms"),
            "accelerators_found": (self.placement or {}).get("accelerators"),
            "person_id_timing": self.config.get("person_id_timing", "early"),
            "reid_apply_lag_frames": int(self.config.get("reid_apply_lag_frames", 30)),
            "detector_device": where(self.detector) or "cpu",
            "person_reid_device": where(self.person_reid),
            "vehicle_reid_device": where(self.vehicle_reid),
            "plate_detector_device": where(getattr(self.plate_detector, "detector", None)),
            "camera_workers": self.camera_workers,
            "detector_intra_op_threads": self.detector_threads,
            "reid_intra_op_threads": self.reid_threads,
            "ocr_intra_op_threads": self.ocr_threads,
            "opencv_threads": self.opencv_threads,
            "decoder_threads": self.decoder_threads,
            "hw_decode_requested": str(self.config.get("hw_decode", "auto")),
            "motion_gate": bool(self.config.get("motion_gate", True)),
            "reid_async": bool(self.config.get("reid_async", True)),
            "cpu_topology": self.topology,
        }

    # ---------------- track helpers ----------------
    def _new_track_state(self, camera_id, track_id, det, item):
        """Create bookkeeping for a newly seen local track."""
        cls = int(det["cls"])
        is_vehicle = cls in VEHICLE_CLASSES
        top_k = self.config.get("top_n_car_crops", 3) if is_vehicle else self.config.get("top_k_crops", 3)
        return {
            "track_key": f"{camera_id}:{track_id}", "camera": camera_id, "track_id": track_id,
            "cls": cls, "class_name": COCO_CLASSES[cls] if cls < len(COCO_CLASSES) else str(cls),
            "is_vehicle": is_vehicle,
            "keeper": CropKeeper(self.config.get("crop_selection", "sharpness_size_straightness"),
                                 top_k, self.config.get("crop_score_weights")),
            "frames_seen": 0, "first_time": item["global_timestamp"],
            "last_time": item["global_timestamp"], "first_frame": item["frame_index"],
            "last_frame": item["frame_index"], "last_seen_step": self.camera_steps[camera_id],
            "global_id": None, "finalized": False, "pending": False, "ended": False,
            "match_result": None, "box": det["box"],
        }

    def _save_thumb(self, track, crops=None):
        """Store the track's best crop as a small image so results can show WHO an ID is."""
        best = crops if crops is not None else track["keeper"].best()
        if not best:
            return
        crop = best[0]["crop"] if isinstance(best[0], dict) else best[0]
        height = crop.shape[0]
        if height > 220:
            scale = 220.0 / height
            crop = cv2.resize(crop, (max(1, int(crop.shape[1] * scale)), 220))
        self.logger.save_image(self.run_dir / "thumbs" / f"{track['track_key'].replace(':', '_')}.jpg", crop)

    def _needs_crops(self, track):
        """Persons stop collecting crops once their identity is decided."""
        if track["is_vehicle"]:
            return not track["finalized"] and not track["pending"]
        return not track["finalized"] and not track["pending"]

    # ---------------- identity work (submitted to the Re-ID worker) ----------------
    def _submit_persons(self, tracks, camera_id, now):
        if not tracks:
            return
        groups = []
        for track in tracks:
            track["pending"] = True
            groups.append([c["crop"] for c in track["keeper"].best()])
        self._submit_job({"kind": "person", "tracks": tracks, "groups": groups,
                          "camera": camera_id, "now": now})

    def _submit_car(self, track, now):
        if track["finalized"] or track["pending"]:
            return
        track["pending"] = True
        self._submit_job({"kind": "car", "tracks": [track], "track": track,
                          "crops": track["keeper"].best(), "camera": track["camera"],
                          "now": now})

    def _submit_job(self, job):
        job["due_step"] = self.step + self.reid_lag
        self._pending.append(job)
        self.reid_worker.submit(job)

    def _apply_due(self, timings=None, flush=False):
        """Apply finished Re-ID jobs whose step has come (all of them if flush)."""
        while self._pending and (flush or self._pending[0]["due_step"] <= self.step):
            job = self._pending.popleft()
            if not job["done"].is_set():
                start = time.perf_counter()
                self.reid_worker.wait(job)
                if timings is not None:
                    timings["queue_wait"] += (time.perf_counter() - start) * 1000.0
            self._apply_jobs([job], timings)

    def _apply_jobs(self, jobs, timings=None):
        """Apply finished Re-ID/plate jobs to the galleries (analysis thread)."""
        for job in jobs:
            if timings is not None:
                for key in ("person_reid", "vehicle_reid", "plate_detect", "ocr"):
                    timings[key] += job.get(f"{key}_ms", 0.0)
            self.logger.log_job({
                "kind": job["kind"], "tracks": len(job.get("tracks", [])),
                "crops": sum(len(g) for g in job.get("groups", [])) if job["kind"] == "person"
                else len(job.get("crops", [])),
                **{key: round(job.get(key, 0.0), 2) for key in
                   ("queued_ms", "person_reid_ms", "vehicle_reid_ms", "plate_detect_ms", "ocr_ms", "total_ms")},
            })
            if job["kind"] == "person":
                self._apply_person_job(job)
            else:
                self._apply_car_job(job)

    def _apply_person_job(self, job):
        tracks = job["tracks"]
        embeddings = job.get("embeddings") or [None] * len(tracks)
        dim = next((len(e) for e in embeddings if e is not None), 512)
        batch = [{"track_key": t["track_key"],
                  "embedding": e if e is not None else np.zeros(dim, np.float32)}
                 for t, e in zip(tracks, embeddings)]
        results = self.person_gallery.match_tracks(batch, job["camera"], job["now"])
        groups = job.get("groups", [])
        for index, (track, result, embedding) in enumerate(zip(tracks, results, embeddings)):
            track["global_id"] = result["global_id"]
            track["finalized"] = True
            track["pending"] = False
            track["match_result"] = result
            track["low_evidence"] = track["frames_seen"] < self.config.get("min_track_frames", 5)
            if not track["ended"]:
                self.person_gallery.set_active(result["global_id"], job["camera"], True)
            group = groups[index] if index < len(groups) else None
            colors = (job.get("colors") or [])[index] if index < len(job.get("colors") or []) else ("", "")
            self._log_identity(track, result, track["last_time"], colors=colors)
            self._release_live_history(track)
            self._save_thumb(track, group)
            self.logger.log_embedding(track["track_key"], track["camera"], "person",
                                      track["last_time"], result["global_id"], None, embedding)

    def _apply_car_job(self, job):
        track = job["track"]
        plate = job.get("plate") or process_car_crops([], None, None, self.config)
        embedding = job.get("embedding")
        plate_text = plate["corrected_text"] if plate["confident"] else None
        result = link_car(
            {"track_key": track["track_key"], "plate": plate_text, "embedding": embedding},
            self.car_gallery, track["camera"], job["now"],
            mode=self.config.get("car_linking", "plate_then_appearance"),
            vehicle_threshold=self.config.get("vehicle_match_threshold", 0.3),
            margin_threshold=self.config.get("margin_threshold", 0.05),
            plate_max_edits=self.config.get("plate_max_edits", 1),
            look_alikes=self.look_alikes)
        track["global_id"] = result["global_id"]
        track["finalized"] = True
        track["pending"] = False
        track["match_result"] = result
        track["low_evidence"] = track["frames_seen"] < self.config.get("min_track_frames", 5)
        track["plate_unreadable"] = not plate["confident"]
        self._log_identity(track, result, job["now"], plate_text=plate["corrected_text"],
                           colors=job.get("colors") or ("", ""))
        self._release_live_history(track)
        self._log_plate(track, plate)
        self._save_thumb(track, job.get("crops"))
        self.logger.log_embedding(track["track_key"], track["camera"], track["class_name"],
                                  track["last_time"], result["global_id"], plate_text, embedding)
        if track["ended"]:
            self.car_gallery.set_active(result["global_id"], track["camera"], False)

    def _release_live_history(self, track):
        """Once a track's ID is decided: stream its earlier boxes if it is a selected person."""
        history = track.pop("hist", None)
        if track["global_id"] in self.target_gids:
            track["emit_live"] = True
            for t, box in history or []:
                self.logger.log_livebox((track["global_id"], track["camera"], t, *box))

    def _log_identity(self, track, result, now, plate_text="", colors=("", "")):
        """Write one identities.csv row."""
        upper, lower = colors or ("", "")
        identity = (self.car_gallery if track["is_vehicle"] else self.person_gallery).identities.get(result["global_id"])
        cameras = ",".join(sorted(identity.cameras)) if identity else track["camera"]
        self.logger.log_identity({
            "track_key": track["track_key"], "global_id": result["global_id"],
            "class": track["class_name"], "cameras": cameras,
            "first_time": round(track["first_time"], 3), "last_time": round(track["last_time"], 3),
            "matched_by": result["matched_by"],
            "match_distance": round(result["distance"], 4) if result.get("distance") is not None else "",
            "margin": round(result["margin"], 4) if result.get("margin") not in (None, float("inf")) else "",
            "uncertain": result.get("uncertain", False),
            "low_evidence": track.get("low_evidence", False),
            "plate_unreadable": track.get("plate_unreadable", False) if track["is_vehicle"] else "",
            "plate_text": plate_text,
            "seeded_target": bool(identity.seeded) if identity else False,
            "upper_color": upper, "lower_color": lower,
        })

    def _log_plate(self, track, plate):
        """Write one plates.csv row, optionally saving the plate crop."""
        crop_file = ""
        if self.config.get("save_crops") and plate.get("plate_crop") is not None:
            crop_file = str(self.run_dir / "crops" / f"{track['track_key'].replace(':', '_')}_plate.jpg")
            self.logger.save_image(crop_file, plate["plate_crop"])
        self.logger.log_plate({
            "track_key": track["track_key"], "camera": track["camera"],
            "raw_text": plate["raw_text"], "corrected_text": plate["corrected_text"],
            "confidence": plate["confidence"], "plate_score": plate["plate_score"],
            "straightness": plate["straightness"], "corners_found": plate["corners_found"],
            "segments_found": plate["segments_found"], "segments_expected": plate["segments_expected"] or "",
            "crop_file": crop_file,
        })

    # ---------------- frame preparation (camera reader threads) ----------------
    def _make_prepare(self, frame_scope):
        gate_enabled = bool(self.config.get("motion_gate", True))
        gates = {c["id"]: MotionGate(threshold=self.config.get("motion_threshold", 0.002))
                 for c in self.cameras}
        can_prepare = isinstance(self.detector, YoloOnnxDetector)
        preprocessing = self.config.get("preprocessing")
        sizes = {c["id"]: c.get("imgsz") for c in self.cameras}

        def prepare(item):
            start = time.perf_counter()
            if frame_scope:
                item["frame"], _ = apply_preprocessing(item["frame"], preprocessing)
            small = item["frame"]
            if can_prepare:
                item["prepared"] = self.detector.prepare(item["frame"], sizes.get(item["camera_id"]))
                # Motion is scored on the detector-sized image (e.g. 480x288),
                # not the 1080p frame: same answer, a fraction of the work.
                small = item["prepared"].pop("image", small)
            item["motion"] = gates[item["camera_id"]].score(small) if gate_enabled else 1.0
            item["preprocess_ms"] = (time.perf_counter() - start) * 1000.0
        return prepare

    # ---------------- detection scheduling ----------------
    def _should_detect(self, item):
        """Motion gate: skip the detector on idle frames of an empty scene."""
        if not self.config.get("motion_gate", True):
            return True
        camera_id = item["camera_id"]
        if self.active[camera_id]:
            return True  # someone is being tracked here: never drop frames
        last = self._last_detect_time.get(camera_id)
        keepalive = float(self.config.get("motion_keepalive_seconds", 2.0))
        if last is None or item["timestamp"] - last >= keepalive:
            return True
        return item.get("motion", 1.0) >= float(self.config.get("motion_threshold", 0.002))

    def _detect_item(self, item):
        """Run the detector on one frame (worker thread or inline)."""
        start = time.perf_counter()
        prepared = item.pop("prepared", None)
        if prepared is not None:
            detections = self.detector.infer(prepared)
        else:
            if self.camera_workers == 1 or isinstance(self.detector, StubDetector):
                self.detector.frame_index = item["frame_index"]
            detections = self.detector.detect(item["frame"])
        return detections, (time.perf_counter() - start) * 1000.0

    def _ordered_detections(self, items):
        """Detect with bounded concurrency; yield (item, detections, timings) in order."""
        self._last_detect_time = {}
        window = max(1, self.camera_workers) * 2
        pending = deque()
        executor = ThreadPoolExecutor(max_workers=self.camera_workers, thread_name_prefix="detect") \
            if self.camera_workers > 1 else None
        source = iter(items)
        try:
            while True:
                while len(pending) < window:
                    item = next(source, None)
                    if item is None:
                        break
                    if self._should_detect(item):
                        self._last_detect_time[item["camera_id"]] = item["timestamp"]
                        future = executor.submit(self._detect_item, item) if executor else None
                        pending.append((item, future, True))
                    else:
                        item.pop("prepared", None)
                        pending.append((item, None, False))
                    if executor is None:
                        break
                if not pending:
                    return
                item, future, detect = pending.popleft()
                timings = {"preprocess": item.get("preprocess_ms", 0.0), "detect": 0.0, "queue_wait": 0.0}
                if not detect:
                    yield item, [], timings, True
                    continue
                if future is None:
                    detections, timings["detect"] = self._detect_item(item)
                else:
                    wait_start = time.perf_counter()
                    detections, timings["detect"] = future.result()
                    timings["queue_wait"] = (time.perf_counter() - wait_start) * 1000.0
                yield item, detections, timings, False
        finally:
            for _, future, _ in pending:
                if future is not None:
                    future.cancel()
            if executor is not None:
                executor.shutdown(wait=True, cancel_futures=True)

    # ---------------- main loop ----------------
    def run(self):
        """Process all cameras and write logs + summary; returns the summary."""
        set_seeds(0)
        config = self.config
        previous_cv_threads = cv2.getNumThreads()
        configure_opencv_threads(self.opencv_threads)
        self.logger = RunLogger(self.run_dir, async_io=bool(config.get("async_logging", True)))
        sampler = SystemSampler(interval=1.0, on_row=self.logger.log_system)
        sampler.start()
        self.reid_worker = ReidWorker(self, async_mode=bool(config.get("reid_async", True)),
                                      max_tracks_per_batch=config.get("reid_batch_tracks", 48))
        self._pending = deque()
        self.reid_lag = max(0, int(config.get("reid_apply_lag_frames", 30)))
        process_fps = config.get("process_fps", 10)
        readers = [CameraReader(c["id"], c["path"], process_fps, c.get("start_offset_seconds", 0.0),
                                hw_decode=config.get("hw_decode", "auto"),
                                decoder_threads=self.decoder_threads,
                                decode_strategy=config.get("decode_strategy", "auto"),
                                time_windows=config.get("time_windows"))
                   for c in self.cameras]
        # Time-based settings follow each camera's real sampling rate (keyframe
        # decoding may sample e.g. 4 fps when 5 were requested).
        self.camera_fps = {r.camera_id: r.effective_fps for r in readers}
        buffer_seconds = float(config.get("track_buffer_seconds", 2.0))
        self.buffer_steps_by_camera = {cid: max(1, int(round(buffer_seconds * fps)))
                                       for cid, fps in self.camera_fps.items()}
        if "tracker_factory" not in self.components:
            for reader in readers:
                if abs(reader.effective_fps - float(process_fps)) > 1e-6:
                    self.trackers[reader.camera_id] = build_tracker(
                        self.tracker_name, dict(config, process_fps=reader.effective_fps))
        decode_info = {r.camera_id: {"strategy": r.strategy, "effective_fps": round(r.effective_fps, 3),
                                     "keyframe_interval_seconds": r.keyframe_interval}
                       for r in readers}

        for camera in self.cameras:
            if "info" not in camera:
                from .video import probe_video
                camera["info"] = probe_video(camera["path"])
        manifest = build_manifest(config, self.cameras, self.registry, self._model_entries(), self.mode)
        manifest["analysis_name"] = self.analysis_name or self.run_dir.name
        manifest["execution"] = dict(self._execution_info(), decode=decode_info)
        manifest["hardware"] = hardware_summary()
        write_manifest(self.run_dir, manifest)
        self._save_targets()
        last_preview = {}

        total_estimate = max(1, sum((sum(b - a for a, b in r.windows) if r.windows else r.duration)
                                    * r.effective_fps for r in readers))
        warmup = int(config.get("warmup_frames", 10))
        frame_scope = config.get("preprocessing", {}).get("scope", "crop") == "frame"
        crop_preprocess = not frame_scope and any(
            isinstance(v, dict) and v.get("enabled") for v in (config.get("preprocessing") or {}).values())
        feeds = [FrameFeed(r, self._make_prepare(frame_scope), depth=config.get("prefetch_frames", 3)).start()
                 for r in readers]
        watermark = {c["id"]: 0.0 for c in self.cameras}
        gated_total = 0
        run_start = time.perf_counter()
        last_progress = 0.0

        try:
            for item, detections, detection_timings, gated in self._ordered_detections(merge_feeds(feeds)):
                if self.cancel_event is not None and self.cancel_event.is_set():
                    break
                run_start += self._wait_if_paused(
                    lambda: self._progress_info(watermark, readers, feeds, time.perf_counter() - run_start, gated_total))
                if self.cancel_event is not None and self.cancel_event.is_set():
                    break
                self.step += 1
                self.processed += 1
                camera_id = item["camera_id"]
                self.camera_steps[camera_id] += 1
                camera_step = self.camera_steps[camera_id]
                frame = item["frame"]
                now = item["global_timestamp"]
                watermark[camera_id] = item["timestamp"]
                gated_total += int(gated)
                is_warmup = camera_step <= warmup
                timings = {stage: 0.0 for stage in STAGES}
                timings["decode"] = item.get("decode_ms", 0.0)
                timings.update(detection_timings)

                # Results of background Re-ID/plate work, applied in order.
                start = time.perf_counter()
                self._apply_due(timings)
                matching_ms = (time.perf_counter() - start) * 1000

                start = time.perf_counter()
                outputs = self.trackers[camera_id].update(detections)
                timings["track"] = (time.perf_counter() - start) * 1000

                start = time.perf_counter()
                seen_ids = set()
                tracks = self.active[camera_id]
                for det in outputs:
                    track_id = det["track_id"]
                    seen_ids.add(track_id)
                    if track_id not in tracks:
                        tracks[track_id] = self._new_track_state(camera_id, track_id, det, item)
                    track = tracks[track_id]
                    track["frames_seen"] += 1
                    track["last_time"] = now
                    track["last_frame"] = item["frame_index"]
                    track["last_seen_step"] = camera_step
                    track["box"] = det["box"]
                    if self.target_gids:
                        # Boxes of the selected people for the smooth live player:
                        # streamed once their ID is known, kept until then.
                        box = [round(v, 1) for v in det["box"]]
                        if track.get("emit_live"):
                            self.logger.log_livebox((track["global_id"], camera_id, round(now, 3), *box))
                        elif not track["finalized"]:
                            track.setdefault("hist", []).append((round(now, 3), box))
                    if self._needs_crops(track):
                        crop = crop_box(frame, det["box"], copy=False)
                        if crop_preprocess:
                            crop, _ = apply_preprocessing(crop, config.get("preprocessing"))
                        track["keeper"].offer(crop, item["frame_index"], now, det["box"])
                    box = det["box"]
                    self.logger.log_track((
                        camera_id, item["frame_index"], round(now, 3), track["class_name"],
                        track["track_key"], round(box[0], 1), round(box[1], 1),
                        round(box[2], 1), round(box[3], 1),
                        track["global_id"] if track["global_id"] is not None else ""))
                timings["crop_score"] = (time.perf_counter() - start) * 1000

                start = time.perf_counter()
                self._matching_step(camera_id, seen_ids, now)
                timings["matching"] = matching_ms + (time.perf_counter() - start) * 1000
                self._live_preview(camera_id, frame, outputs, now, last_preview)

                if self.mode == "inspection":
                    start = time.perf_counter()
                    self._draw(frame, camera_id, now)
                    timings["visualization"] = (time.perf_counter() - start) * 1000

                start = time.perf_counter()
                gallery_size = len(self.person_gallery.identities) + len(self.car_gallery.identities)
                active_count = sum(len(t) for t in self.active.values())
                row = {"camera": camera_id, "frame_index": item["frame_index"],
                       "timestamp": round(now, 3), "processed": True, "warmup": is_warmup,
                       "gated": gated, "motion": round(item.get("motion", 1.0), 4),
                       "detections": len(detections), "active_tracks": active_count,
                       "gallery_size": gallery_size, "skipped": item.get("skipped", 0),
                       "reid_backlog": self.reid_worker.backlog()}
                timings["logging"] = (time.perf_counter() - start) * 1000
                row.update({f"{stage}_ms": round(timings[stage], 3) for stage in STAGES})
                self.logger.log_frame(row)
                if self.step % 500 == 0:
                    self.logger.flush_all()

                elapsed = time.perf_counter() - run_start
                if elapsed - last_progress >= 0.5:
                    last_progress = elapsed
                    info = self._progress_info(watermark, readers, feeds, elapsed, gated_total)
                    self.logger.write_progress(info)
                    if self.progress:
                        self._report(self.processed, int(total_estimate), info=info)
        finally:
            for feed in feeds:
                feed.stop()
            # Finalize everything still active at the end of the videos.
            final_now = max((t["last_time"] for cam in self.active.values() for t in cam.values()), default=0.0)
            for camera_id, tracks in self.active.items():
                persons = [t for t in tracks.values()
                           if not t["is_vehicle"] and not t["finalized"] and not t["pending"]]
                for track in tracks.values():
                    track["ended"] = True
                self._submit_persons(persons, camera_id, final_now)
                for track in list(tracks.values()):
                    if track["is_vehicle"]:
                        self._submit_car(track, final_now)
            self._apply_due(flush=True)
            self.reid_worker.close()
            for camera_id, tracks in self.active.items():
                for track in tracks.values():
                    if track["global_id"] is not None:
                        gallery = self.car_gallery if track["is_vehicle"] else self.person_gallery
                        gallery.set_active(track["global_id"], camera_id, False)
            system_rows = sampler.stop()
            elapsed = time.perf_counter() - run_start
            self.logger.write_progress(dict(self._progress_info(watermark, readers, feeds, elapsed,
                                                                gated_total), finished=True))
            self.logger.close()
            configure_opencv_threads(previous_cv_threads)
            if self.mode == "inspection":
                cv2.destroyAllWindows()

        extra = {"person_reid_model": self.person_reid_name,
                 "vehicle_reid_model": self.vehicle_reid_name,
                 "plate_stage_enabled": self.plate_detector is not None,
                 "ocr_engine": self.ocr_name if self.ocr else None,
                 "seeded_targets": len(self.targets),
                 "paused_seconds": round(self.paused_seconds, 1),
                 "hw_decode_active": {r.camera_id: r.hw_active for r in readers},
                 "decode": decode_info,
                 "reid_worker_error": str(self.reid_worker.error) if self.reid_worker.error else None,
                 **self._execution_info()}
        extra["device"] = extra["detector_device"]
        summary = self.logger.write_summary(manifest, system_rows, extra)
        try:
            from .runindex import build_index
            build_index(self.run_dir)
        except Exception as error:  # the index can be rebuilt on first use
            summary["index_error"] = str(error)
        if self.progress:
            self._report(self.processed, int(total_estimate), done=True)
        return summary

    def _save_targets(self):
        """Store what the user clicked, so results can show WHO was selected."""
        if not self.targets:
            return
        folder = self.run_dir / "targets"
        folder.mkdir(parents=True, exist_ok=True)
        records = []
        cameras = {c["id"]: c for c in self.cameras}
        for target in self.targets:
            record = {k: target.get(k) for k in ("id", "global_id", "kind", "camera_id", "time",
                                                 "frame_index", "box", "plate", "class_name", "conf")}
            record["embedding"] = target.get("embedding")
            camera = cameras.get(target.get("camera_id"))
            try:
                from .video import frame_at
                frame, _, _ = frame_at(camera["path"], float(target.get("time") or 0.0))
            except Exception:
                frame = None
            if frame is not None and target.get("box"):
                x1, y1, x2, y2 = [int(v) for v in target["box"]]
                crop = frame[max(0, y1):max(y1 + 1, y2), max(0, x1):max(x1 + 1, x2)].copy()
                marked = frame.copy()
                cv2.rectangle(marked, (x1, y1), (x2, y2), (106, 154, 211), 4)
                scale = 960.0 / marked.shape[1]
                marked = cv2.resize(marked, (960, int(marked.shape[0] * scale)), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(folder / f"{target['id']}_frame.jpg"), marked)
                cv2.imwrite(str(folder / f"{target['id']}_crop.jpg"), crop)
            records.append(record)
        import json as _json
        (folder / "targets.json").write_text(_json.dumps(records), encoding="utf-8")

    def _live_preview(self, camera_id, frame, outputs, now, last_preview):
        """Live pictures, focused on the selection.

        A camera where a selected person/car is visible gets a 640 px picture
        about twice a second with a box on THEM only. Other cameras get a plain
        320 px picture every 15 s (no boxes). Far less work than boxing
        everyone, and the live view stays calm.
        """
        tracks = self.active[camera_id]
        mine = [det for det in outputs
                if (tracks.get(det["track_id"]) or {}).get("global_id") in self.target_gids]
        wall = time.perf_counter()
        if mine:
            self._target_seen[camera_id] = (wall, now)
        mine = []  # boxes now come from live_boxes.csv (smooth player); overview stays plain
        interval = 15.0
        if wall - last_preview.get(camera_id, -1e9) < interval:
            return
        last_preview[camera_id] = wall
        width = 320
        scale = width / frame.shape[1]
        small = cv2.resize(frame, (width, int(frame.shape[0] * scale)), interpolation=cv2.INTER_AREA)
        for det in mine:
            gid = tracks[det["track_id"]]["global_id"]
            x1, y1, x2, y2 = [int(v * scale) for v in det["box"]]
            cv2.rectangle(small, (x1, y1), (x2, y2), (106, 154, 211), 3)
            cv2.putText(small, f"#{gid}", (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (106, 154, 211), 2, cv2.LINE_AA)
        name = f"{camera_id}.jpg" if mine else f"{camera_id}_overview.jpg"
        self.logger.save_image(self.run_dir / "live" / name, small)

    def _wait_if_paused(self, progress_info):
        """Block while paused. Readers and detectors stop by themselves (their
        queues are bounded), so a paused analysis uses almost no CPU."""
        if self.pause_event is None or not self.pause_event.is_set():
            return 0.0
        start = time.perf_counter()
        self.logger.write_progress(dict(progress_info(), paused=True))
        while self.pause_event.is_set():
            if self.cancel_event is not None and self.cancel_event.is_set():
                break
            time.sleep(0.2)
        paused = time.perf_counter() - start
        self.paused_seconds += paused
        self.logger.wall_start += paused  # paused time does not count as analysis time
        return paused

    def _report(self, processed, total, done=False, info=None):
        """Call the progress callback (older callbacks take no ``info``)."""
        try:
            self.progress(processed, total, done=done, info=info)
        except TypeError:
            self.progress(processed, total, done=done)

    def _progress_info(self, watermark, readers, feeds, elapsed, gated_total):
        durations = {r.camera_id: r.duration for r in readers}
        slowest = min(watermark.values()) if watermark else 0.0
        return {
            "elapsed_seconds": round(elapsed, 1),
            "processed": self.processed,
            "frames_per_second": round(self.processed / elapsed, 2) if elapsed > 0 else 0.0,
            "timeline_speed": round(slowest / elapsed, 3) if elapsed > 0 else 0.0,
            "watermark_seconds": {k: round(v, 2) for k, v in watermark.items()},
            "duration_seconds": durations,
            "motion_gated_frames": gated_total,
            "reid_backlog": self.reid_worker.backlog(),
            "prefetch_depth": {f.reader.camera_id: f.depth() for f in feeds},
            "log_backlog": self.logger.pending(),
            "hw_decode_active": {r.camera_id: r.hw_active for r in readers},
            "paused_seconds": round(self.paused_seconds, 1),
            # Cameras where a selected person/car was seen in the last 3 s (live focus).
            "target_cameras": {cam: {"seconds_ago": round(time.perf_counter() - wall, 1), "t": round(t, 2)}
                               for cam, (wall, t) in self._target_seen.items()
                               if time.perf_counter() - wall <= 3.0},
            "target_last_seen": {cam: round(t, 2) for cam, (wall, t) in self._target_seen.items()},
        }

    def _matching_step(self, camera_id, seen_ids, now):
        """Track stability/expiry for one camera; heavy work goes to the worker."""
        tracks = self.active[camera_id]
        camera_step = self.camera_steps[camera_id]
        min_frames = self.config.get("min_track_frames", 5)
        buffer_steps = self.buffer_steps_by_camera.get(camera_id, self.buffer_steps)
        ended = [t for t in tracks.values() if camera_step - t["last_seen_step"] > buffer_steps]
        # person_id_timing: "early" decides a person's ID after min_track_frames
        # (fast to appear); "at_end" waits until the track ends and uses its best
        # crops over the whole track (more evidence, IDs appear later).
        early = self.config.get("person_id_timing", "early") != "at_end"
        newly_stable = [t for tid, t in tracks.items()
                        if early and tid in seen_ids and not t["is_vehicle"] and not t["finalized"]
                        and not t["pending"] and t["frames_seen"] >= min_frames]
        ended_persons = [t for t in ended if not t["is_vehicle"] and not t["finalized"]
                         and not t["pending"]]
        for track in ended:
            track["ended"] = True
        self._submit_persons(newly_stable + ended_persons, camera_id, now)
        for track in ended:
            if track["is_vehicle"]:
                self._submit_car(track, now)
            elif track["global_id"] is not None:
                self.person_gallery.set_active(track["global_id"], camera_id, False)
            del tracks[track["track_id"]]

    # ---------------- inspection drawing ----------------
    def _draw(self, frame, camera_id, now):
        """Draw boxes and global IDs; key T toggles trails."""
        display = frame.copy()
        for track in self.active[camera_id].values():
            box = track.get("box")
            if box is None:
                continue
            x1, y1, x2, y2 = [int(v) for v in box]
            gid = track["global_id"]
            color = self._id_color(gid)
            cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
            label = f"ID {gid}" if gid is not None else "..."
            cv2.putText(display, label, (x1, max(y1 - 6, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(display, f"trails: {'on' if self.show_trails else 'off'} (T)",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow(f"inspection - {camera_id}", display)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("t"):
            self.show_trails = not self.show_trails

    @staticmethod
    def _id_color(global_id):
        """Stable BGR colour from a global ID."""
        if global_id is None:
            return (160, 160, 160)
        rng = np.random.RandomState(int(global_id) % (2 ** 31))
        return tuple(int(c) for c in rng.randint(60, 255, 3))
