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
                                         ready tracks, plus single-picture checks
                                         of the selected people's tracks
  log writer (1)                         CSV rows, embeddings, thumbnails,
                                         progress.json

The analysis thread only does light bookkeeping; every heavy step runs in
parallel elsewhere, with bounded queues so memory stays flat on long runs.
People only (cars were removed to focus on following a person reliably).
Accuracy rules, each explained where it lives:
  - only CLEAN crops (nobody overlapping, not cut by the picture edge) are
    used to describe a person;
  - an ID is decided only with enough clean, large-enough pictures;
  - links are strong / possible / new with thresholds calibrated per model
    (matching.py); only strong links teach an identity;
  - tracks of the selected people are re-checked about once a second; if the
    picture stops looking like them twice in a row the track is split there
    (the in-camera tracker swapped people in a crowd).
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
from .config import load_yaml, PROJECT_ROOT, WORK_ROOT
from .detectors import build_detector, StubDetector, YoloOnnxDetector, COCO_CLASSES
from .trackers import build_tracker, iou_matrix
from .reid import build_reid, embed_tracks
from .selection import CropKeeper, crop_box
from .preprocessing import apply_preprocessing
from .matching import Gallery
from .geometry import CameraGeometry, as_array, foot
from .video import CameraReader, FrameFeed, MotionGate, merge_feeds
from .runlog import RunLogger, STAGES
from .appearance import clothing_colors
from .sampler import SystemSampler
from .manifest import build_manifest, write_manifest, set_seeds
from .registry import load_registry, get_model, models_of_type, refresh_status, weights_path
from .placement import plan as plan_placement, accelerators
from .onnx_backend import rect_shape

PERSON_ID_START = 1

# The models the app uses (chosen by measurement on real footage, see
# docs/ACCURACY_LOG.md). There is no model menu any more: these are the most
# accurate models that still run comfortably on an ordinary laptop.
AUTO_PREFERENCE = {
    "tracker": ["bytetrack", "ocsort"],
    "detector": ["yolo11s", "yolo11n"],
}
# Re-ID: best separation of different people on our footage first (d-prime,
# tools/reid_benchmark.py); OSNet-AIN next (built for unseen cameras, and the
# model we fine-tune in step 4).
# Intel 0277 + our round-2 model first: better on every measure on a site never
# tuned on (docs/ACCURACY_LOG.md, Measurement 13), same speed on the iGPU.
PERSON_REID_PREFERENCE = ["person_reid_ensemble_r2", "person_reid_retail_0277", "osnet_ain_x1_0_msmt17", "person_reid_retail_0286",
                          "osnet_x1_0_msmt17", "osnet_x0_25", "histogram_person"]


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
    preference = PERSON_REID_PREFERENCE if domain == "person" else []
    for candidate in preference:
        entry = get_model(registry, candidate, model_type="reid", domain=domain)
        if entry and refresh_status(entry) == "ready":
            members = [get_model(registry, m, model_type="reid", domain=domain) for m in entry.get("members", [])]
            if all(m and refresh_status(m) == "ready" for m in members):  # an ensemble needs every member
                return candidate
    return None


def resolve_model_name(registry, name, model_type):
    """Resolve 'auto' (or empty) for the detector / tracker."""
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
            job["person_reid_ms"] = 0.0
        person_jobs = [j for j in jobs if j["kind"] in ("person", "verify", "refresh")]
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
                if job["kind"] == "person":
                    job["colors"] = [clothing_colors(g[0]) if g else ("", "") for g in job["groups"]]
                position += count
                job["person_reid_ms"] = elapsed * count / total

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
        self.run_dir = Path(run_dir) if run_dir else WORK_ROOT / "runs" / time.strftime("%Y%m%d_%H%M%S")
        self.registry = registry or load_registry()
        self.components = components or {}  # stub overrides for the self-test
        self.progress = progress
        self.cancel_event = cancel_event
        self.pause_event = pause_event  # set = paused (see _wait_if_paused)
        self.paused_seconds = 0.0
        self.analysis_name = analysis_name
        # Live view follows only the people the user selected.
        self.targets = [t for t in self.targets if t.get("kind", "person") == "person"]
        self.target_gids = {t.get("global_id") for t in self.targets if t.get("global_id") is not None}
        self.split_count = 0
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
        self.geometry = None    # CameraGeometry when a learned file matches these videos
        self.geometry_cam = {}  # run camera id -> camera name in the geometry file
        self.id_paths = {}      # global id -> {camera name: [(t, foot x, foot y, height)]}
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
        self.opencv_threads = int(config.get("opencv_threads", 0) or 0) or 2
        decoder = int(config.get("decoder_threads", 0) or 0)
        self.decoder_threads = decoder if decoder > 0 else max(1, min(4, budget // cameras))

    # ---------------- component setup ----------------
    def _component_config(self, **extra):
        config = dict(self.config)
        config.update(extra)
        return config

    def _build_components(self):
        """Create the detector, trackers and the person Re-ID embedder."""
        config = self.config
        self.config["classes"] = [0]  # people only
        registry = self.registry
        for entry in registry["models"].values():
            refresh_status(entry)
        self.detector_name = resolve_model_name(registry, config.get("detector"), "detector")
        self.tracker_name = resolve_model_name(registry, config.get("tracker"), "tracker")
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
        reid_config = self._component_config(reid_threads=self.reid_threads)
        self.person_reid = self.components.get("person_reid")
        if self.person_reid is None and person_name:
            self.person_reid = build_reid(get_model(registry, person_name, "reid", "person"),
                                          dict(reid_config, device=self._device_for("person_reid")), "person")
        self.person_reid_name = person_name

        # Decision thresholds belong to the Re-ID model (each model measures
        # distance on its own scale); calibrated by tools/reid_benchmark.py.
        entry = get_model(registry, person_name, "reid", "person") if person_name else None
        calibrated = (entry or {}).get("thresholds") or {}
        self.thresholds = {
            "strict": float(calibrated.get("strict", config.get("match_threshold", 0.3))),
            "possible": float(calibrated.get("possible", config.get("possible_threshold", 0.4))),
            "switch": float(calibrated.get("switch", config.get("switch_threshold", 0.5))),
            "margin": float(calibrated.get("margin", config.get("margin_threshold", 0.05))),
            "source": "calibrated" if calibrated else "config",
        }
        # Experiments only (tools/score_run.py --thresholds): try other values
        # without editing the registry. Never set from the web app (managed key).
        experiment = config.get("threshold_experiment") or {}
        if experiment:
            self.thresholds.update({k: float(v) for k, v in experiment.items() if k in self.thresholds})
            self.thresholds["source"] = "experiment"
        self.person_gallery = Gallery(
            self.thresholds["strict"], self.thresholds["possible"], self.thresholds["margin"],
            config.get("embeddings_per_id", 5), config.get("gallery_ttl_seconds", 1800),
            object_class="person", id_start=PERSON_ID_START)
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
            if entry.get("backend") == "ensemble":
                # Several networks used as one: place them by the heaviest member
                # (all members then run on that device).
                members = [get_model(registry, name, "reid", "person") for name in entry.get("members", [])]
                files = [weights_path(m) for m in members if m]
                files = [f for f in files if f is not None and f.exists()]
                if files:
                    roles[role] = {"path": max(files, key=lambda f: f.stat().st_size), "shape": shape,
                                   "calls_per_second": calls_per_second * len(files)}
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
            add("person_reid", get_model(registry, person, "reid", "person"), [8, 3, 256, 128], 4.0)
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
        """Pre-load the gallery with the people the user selected.

        Each selected person starts with several reference pictures (the
        clicked frame plus nearby frames: different poses), embedded with THIS
        run's Re-ID model. Stored vectors from another model would be compared
        on the wrong scale, so saved crops are re-embedded whenever possible.
        """
        for target in self.targets:
            vectors = self._target_vectors(target)
            embedding, extra = (vectors[0], vectors[1:]) if vectors else (None, [])
            negatives = [np.asarray(v, dtype=np.float32) for v in target.get("negative_embeddings") or []
                         if target.get("reid_model") == self.person_reid_name]
            self.person_gallery.seed(embedding, now=0.0, global_id=target["global_id"],
                                     camera_id=target.get("camera_id"), extra=extra, negatives=negatives,
                                     color=target.get("upper_color", ""))

    def _target_vectors(self, target):
        """Reference vectors for one selected person, from this run's model."""
        files = [Path(f) for f in target.get("crop_files") or [] if f and Path(f).exists()]
        if self.person_reid is not None and files:
            crops = [c for c in (cv2.imread(str(f)) for f in files) if c is not None and c.size]
            if crops:
                vectors = self.person_reid.embed(crops)
                return [np.asarray(v, dtype=np.float32) for v in vectors]
        same_model = target.get("reid_model") in (None, self.person_reid_name)
        vectors = [target.get("embedding")] + list(target.get("extra_embeddings") or [])
        return [np.asarray(v, dtype=np.float32) for v in vectors if v is not None and same_model]

    def _model_entries(self):
        """Registry entries actually used, for the manifest."""
        used = []
        names = [(self.detector_name, "detector", None),
                 (self.tracker_name, "tracker", None),
                 (self.person_reid_name, "reid", "person")]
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
            "match_thresholds": self.thresholds,
            "camera_workers": self.camera_workers,
            "detector_intra_op_threads": self.detector_threads,
            "reid_intra_op_threads": self.reid_threads,
            "opencv_threads": self.opencv_threads,
            "decoder_threads": self.decoder_threads,
            "hw_decode_requested": str(self.config.get("hw_decode", "auto")),
            "motion_gate": bool(self.config.get("motion_gate", True)),
            "reid_async": bool(self.config.get("reid_async", True)),
            "cpu_topology": self.topology,
        }

    # ---------------- track helpers ----------------
    def _new_track_state(self, camera_id, track_id, det, item, part=0):
        """Create bookkeeping for a newly seen local track (``part`` > 0 after a split)."""
        cls = int(det.get("cls", 0))
        top_k = self.config.get("top_k_crops", 5)
        strategy = self.config.get("crop_selection", "sharpness_size_straightness")
        suffix = f".{part}" if part else ""
        return {
            "track_key": f"{camera_id}:{track_id}{suffix}", "camera": camera_id, "track_id": track_id,
            "part": part, "cls": cls, "class_name": COCO_CLASSES[cls] if cls < len(COCO_CLASSES) else str(cls),
            "is_vehicle": False,
            "keeper": CropKeeper(strategy, top_k, self.config.get("crop_score_weights")),
            # pictures with someone overlapping: used only if no clean picture ever comes
            "fallback": CropKeeper(strategy, 2, self.config.get("crop_score_weights")),
            # crop_refresh: pictures spread over the track's whole life, described again when it ends
            "life": (CropKeeper("spread", int(self.config.get("refresh_crops", 8)),
                                self.config.get("crop_score_weights")) if self._refresh_on() else None),
            "last_life": float("-inf"),
            "clean_crops": 0, "max_height": 0.0,
            "frames_seen": 0, "first_time": item["global_timestamp"],
            "last_time": item["global_timestamp"], "first_frame": item["frame_index"],
            "last_frame": item["frame_index"], "last_seen_step": self.camera_steps[camera_id],
            "global_id": None, "finalized": False, "pending": False, "ended": False,
            "match_result": None, "box": det["box"], "level": None, "embedding": None,
            "verify_fail": 0, "last_verify": item["global_timestamp"], "verify_pending": False,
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

    def _refresh_on(self):
        setting = self.config.get("crop_refresh", "off")
        return setting not in (None, False) and str(setting).strip().lower() not in ("off", "false", "no", "0", "")

    def _submit_refresh(self, tracks, camera_id, now):
        """Describe ended tracks again from pictures spread over their whole life (crop_refresh)."""
        tracks = [t for t in tracks if t.get("life") is not None and len(t["life"].crops) >= 2]
        if tracks:
            self._submit_job({"kind": "refresh", "tracks": tracks,
                              "groups": [[c["crop"] for c in t["life"].crops] for t in tracks],
                              "camera": camera_id, "now": now})

    def _needs_crops(self, track):
        """Tracks stop collecting crops once their identity is decided."""
        return not track["finalized"] and not track["pending"]

    def _quality_ok(self, track):
        """Enough clean, large pictures to make a confident decision?"""
        return (track["clean_crops"] >= int(self.config.get("min_clean_crops", 2))
                and track["max_height"] >= float(self.config.get("reid_min_height", 100)))

    @staticmethod
    def _clean_boxes(outputs, detections, width, height, overlap=0.2):
        """For each tracked box: True when it is a clean picture of ONE person.

        Clean = no other person covers more than ``overlap`` of its area, and
        it is not cut by the picture edge. Crops with two people in them
        describe neither person well; they were the main way a stranger's look
        leaked into someone's identity. (Covered share, not IoU: in a crowd
        boxes touch all the time, and a small corner overlap does no harm;
        measured on the test clips: 69% clean pictures vs 57% with IoU 0.05.)
        """
        if not outputs:
            return []
        boxes = np.asarray([d["box"] for d in outputs], dtype=np.float32)
        others = np.asarray([d["box"] for d in detections], dtype=np.float32) if detections else np.zeros((0, 4))
        clean = np.ones(len(outputs), dtype=bool)
        if len(others):
            ious = iou_matrix(boxes, others)
            x1 = np.maximum(boxes[:, None, 0], others[None, :, 0])
            y1 = np.maximum(boxes[:, None, 1], others[None, :, 1])
            x2 = np.minimum(boxes[:, None, 2], others[None, :, 2])
            y2 = np.minimum(boxes[:, None, 3], others[None, :, 3])
            inter = np.maximum(x2 - x1, 0) * np.maximum(y2 - y1, 0)
            area = np.maximum((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]), 1e-6)
            covered = inter / area[:, None]
            # Its own detection: the best-overlapping one. (The tracker reports a
            # smoothed box, so its own detection may overlap it well below 0.9.)
            own = ious.argmax(axis=1)
            rows = np.arange(len(boxes))
            covered[rows[ious[rows, own] > 0.3], own[ious[rows, own] > 0.3]] = 0.0
            clean &= covered.max(axis=1) <= overlap
        margin = 3.0
        clean &= (boxes[:, 0] > margin) & (boxes[:, 1] > margin)
        clean &= (boxes[:, 2] < width - margin) & (boxes[:, 3] < height - margin)
        return clean.tolist()

    # ---------------- identity work (submitted to the Re-ID worker) ----------------
    def _submit_persons(self, tracks, camera_id, now):
        if not tracks:
            return
        groups = []
        for track in tracks:
            track["pending"] = True
            best = track["keeper"].best() or track["fallback"].best()
            groups.append([c["crop"] for c in best])
        self._submit_job({"kind": "person", "tracks": tracks, "groups": groups,
                          "camera": camera_id, "now": now})

    def _submit_verify(self, track, crop, now):
        """Re-check that a selected person's track still shows them (one picture)."""
        track["verify_pending"] = True
        track["last_verify"] = now
        self._submit_job({"kind": "verify", "tracks": [track], "track": track, "groups": [[crop.copy()]],
                          "camera": track["camera"], "now": now})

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
                timings["person_reid"] += job.get("person_reid_ms", 0.0)
            self.logger.log_job({
                "kind": job["kind"], "tracks": len(job.get("tracks", [])),
                "crops": sum(len(g) for g in job.get("groups", [])),
                **{key: round(job.get(key, 0.0), 2) for key in ("queued_ms", "person_reid_ms", "total_ms")},
            })
            if job["kind"] == "person":
                self._apply_person_job(job)
            elif job["kind"] == "refresh":
                self._apply_refresh_job(job)
            else:
                self._apply_verify_job(job)

    def _apply_person_job(self, job):
        tracks = job["tracks"]
        embeddings = job.get("embeddings") or [None] * len(tracks)
        dim = self._embedding_dim(embeddings)
        all_colors = job.get("colors") or []
        batch = [{"track_key": t["track_key"],
                  "embedding": e if e is not None else np.zeros(dim, np.float32),
                  "quality_ok": e is not None and self._quality_ok(t),
                  "color": (all_colors[i][0] if i < len(all_colors) else "")}
                 for i, (t, e) in enumerate(zip(tracks, embeddings))]
        evidence, neutral = None, None
        if self.geometry is not None:
            for item, embedding in zip(batch, embeddings):
                item["appearance_missing"] = embedding is None
            evidence = self._geometry_evidence(tracks, job["camera"], job["now"])
            neutral = self.geometry.neutral_distance
        results = self.person_gallery.match_tracks(batch, job["camera"], job["now"],
                                                   evidence=evidence, neutral_distance=neutral)
        groups = job.get("groups", [])
        for index, (track, result, embedding) in enumerate(zip(tracks, results, embeddings)):
            track["global_id"] = result["global_id"]
            track["finalized"] = True
            track["pending"] = False
            track["match_result"] = result
            track["level"] = result.get("level")
            track["embedding"] = embedding
            track["low_evidence"] = not batch[index]["quality_ok"]
            if self.geometry is not None and track["level"] != "possible":
                for sample in track.get("path", []):  # where this identity has been, for later decisions
                    self._remember_position(track["global_id"], track["camera"], sample)
            if not track["ended"]:
                self.person_gallery.set_active(result["global_id"], job["camera"], True)
            group = groups[index] if index < len(groups) else None
            colors = all_colors[index] if index < len(all_colors) else ("", "")
            self._log_identity(track, result, track["last_time"], colors=colors)
            self._release_live_history(track)
            self._save_thumb(track, group)
            self.logger.log_embedding(track["track_key"], track["camera"], "person",
                                      track["last_time"], result["global_id"], None, embedding)

    def _apply_refresh_job(self, job):
        """Store the whole-life description of ended tracks. It replaces the early one after the run
        (identity joining and search use the LAST description written for each track)."""
        for track, embedding in zip(job["tracks"], job.get("embeddings") or []):
            if embedding is None or track["global_id"] is None:
                continue
            track["embedding"] = embedding
            self.logger.log_embedding(track["track_key"], track["camera"], "person",
                                      track["last_time"], track["global_id"], None, embedding)

    def _apply_verify_job(self, job):
        """In-camera swap check for a selected person's track.

        The new picture is compared with the track's own description and with
        the person's reference pictures; if it matches neither (distance above
        the calibrated swap threshold) twice in a row, the tracker has most
        likely jumped to someone else in a crowd: the track is split there and
        the new part gets its own, fresh identity decision.
        """
        track = job["track"]
        track["verify_pending"] = False
        embeddings = job.get("embeddings") or []
        current = self.active.get(track["camera"], {}).get(track["track_id"])
        if current is not track or track["ended"] or not embeddings or embeddings[0] is None:
            return
        if track.get("embedding") is None:
            return
        vector = np.asarray(embeddings[0], dtype=np.float32)
        own = 1.0 - float(np.dot(vector, track["embedding"]))
        identity = self.person_gallery.identities.get(track["global_id"])
        reference = identity.distance_to(vector) if identity is not None else own
        distance = min(own, reference)
        if distance > self.thresholds["switch"]:
            track["verify_fail"] += 1
        else:
            track["verify_fail"] = 0
        if track["verify_fail"] >= int(self.config.get("switch_confirmations", 2)):
            self._split_track(track, job["now"], distance)

    def _merge_identities(self):
        """Join identities that are clearly one person, now that the run is over (consolidate.py)."""
        try:  # one description per track (the whole-life one when crop_refresh wrote one)
            from .consolidate import keep_last_descriptions
            keep_last_descriptions(self.run_dir)
        except Exception:
            pass
        setting = self.config.get("identity_merge", "on")
        if setting in (None, False) or str(setting).strip().lower() in ("off", "false", "no", "0", ""):
            return None
        try:
            from .consolidate import consolidate
            # Same distance scale as the Re-ID model: by default its calibrated strict
            # threshold (0.46 for Intel 0277; 0.40-0.45 chosen on the development minutes).
            threshold = self.config.get("identity_merge_threshold") or self.thresholds["strict"]
            return consolidate(self.run_dir, threshold=float(threshold), use_geometry=self.geometry is not None)
        except Exception as error:  # never lose a finished run over this step
            return {"error": str(error)}

    def _embedding_dim(self, embeddings):
        """Length of the Re-ID model's appearance vectors (256 for Intel 0277, 512 for OSNet).

        Needed for the empty vector of a track without any usable picture. It
        must come from the model in use, also when NO track in this batch has a
        picture; a fixed 512 crashed the comparison with 256-long vectors.
        """
        for e in embeddings:
            if e is not None:
                self.embedding_dim = len(e)
                return self.embedding_dim
        if getattr(self, "embedding_dim", None):
            return self.embedding_dim
        for identity in self.person_gallery.identities.values():
            matrix = identity.matrix()
            if matrix is not None:
                self.embedding_dim = int(matrix.shape[1])
                return self.embedding_dim
        return 512

    # ---------------- where and when (camera geometry, see geometry.py) ----------------
    def _load_geometry(self):
        """Use the learned camera geometry when a file matches these videos (config camera_geometry)."""
        self.geometry, self.geometry_cam = None, {}
        setting = self.config.get("camera_geometry", "off")
        if setting in (None, False) or str(setting).strip().lower() in ("off", "false", "no", "0", ""):
            return
        videos = [dict(c.get("info") or {}, name=c.get("name", c["id"]), camera_id=c["id"]) for c in self.cameras]
        geometry, names = CameraGeometry.for_videos(videos, model=self.person_reid_name)
        if geometry is None:
            return
        self.geometry = geometry
        self.geometry_cam = {camera_id: name for name, camera_id in names.items()}

    def _record_position(self, track, camera_id, now, box):
        """Foot point of a track about 5 times a second (and of its identity once decided)."""
        path = track.setdefault("path", [])
        if path and now - path[-1][0] < 0.2:
            return
        x, y, h = foot(box)
        sample = (now, x, y, h)
        path.append(sample)
        if len(path) > 900:
            del path[:300]
        if track["global_id"] is not None and track.get("level") != "possible":
            self._remember_position(track["global_id"], camera_id, sample)

    def _remember_position(self, global_id, camera_id, sample, keep_seconds=60.0):
        name = self.geometry_cam.get(camera_id)
        if name is None:
            return
        samples = self.id_paths.setdefault(global_id, {}).setdefault(name, [])
        if samples and sample[0] <= samples[-1][0]:
            return
        samples.append(sample)
        if len(samples) > 400 and sample[0] - samples[0][0] > keep_seconds:
            cut = next(i for i, s in enumerate(samples) if sample[0] - s[0] <= keep_seconds)
            del samples[:cut]

    def _geometry_evidence(self, tracks, camera_id, now):
        """{(row, global id): (shift, details)} for identities seen recently in OTHER cameras."""
        cam = self.geometry_cam.get(camera_id)
        if cam is None:
            return {}
        horizon = self.geometry.max_gap
        others = {}
        for gid, by_camera in self.id_paths.items():
            recent = [(name, as_array(samples)) for name, samples in by_camera.items()
                      if name != cam and samples and samples[-1][0] >= now - horizon - 60.0]
            if recent:
                others[gid] = recent
        out = {}
        for row, track in enumerate(tracks):
            path = as_array(track.get("path", []))
            if len(path) == 0:
                continue
            for gid, recent in others.items():
                shift, details = self.geometry.evidence(cam, path, recent)
                if details is not None:
                    out[(row, gid)] = (shift, details)
        return out

    def _split_track(self, track, now, distance):
        """End this part of a track; the same in-camera track continues as a new part."""
        camera_id = track["camera"]
        self.split_count += 1
        if track["global_id"] is not None:
            self.person_gallery.set_active(track["global_id"], camera_id, False)
        self.logger.log_job({"kind": "split", "tracks": 1, "crops": 0, "queued_ms": 0.0,
                             "person_reid_ms": round(distance, 4), "total_ms": 0.0})
        item = {"global_timestamp": now, "frame_index": track["last_frame"]}
        fresh = self._new_track_state(camera_id, track["track_id"], {"box": track["box"], "cls": 0}, item,
                                      part=track.get("part", 0) + 1)
        fresh["last_seen_step"] = track["last_seen_step"]
        self.active[camera_id][track["track_id"]] = fresh
        track["ended"] = True

    def _release_live_history(self, track):
        """Once a track's ID is decided: stream its earlier boxes if it is a CONFIDENTLY selected person."""
        history = track.pop("hist", None)
        if track["global_id"] in self.target_gids and track.get("level") != "possible":
            track["emit_live"] = True
            for t, box in history or []:
                self.logger.log_livebox((track["global_id"], track["camera"], t, *box))

    def _log_identity(self, track, result, now, colors=("", "")):
        """Write one identities.csv row."""
        upper, lower = colors or ("", "")
        identity = self.person_gallery.identities.get(result["global_id"])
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
            "seeded_target": bool(identity.seeded) if identity else False,
            "upper_color": upper, "lower_color": lower,
            "level": result.get("level", ""), "reason": result.get("reason", ""),
            "clean_crops": track.get("clean_crops", 0),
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
        self._load_geometry()
        manifest = build_manifest(config, self.cameras, self.registry, self._model_entries(), self.mode)
        manifest["analysis_name"] = self.analysis_name or self.run_dir.name
        manifest["execution"] = dict(self._execution_info(), decode=decode_info,
                                     camera_geometry=self.geometry.path.name if self.geometry else None)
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
                clean_flags = self._clean_boxes(outputs, detections, frame.shape[1], frame.shape[0],
                                                float(config.get("crop_overlap", 0.2)))
                verify_every = float(config.get("verify_seconds", 1.0))
                min_height = float(config.get("reid_min_height", 100))
                for det, clean in zip(outputs, clean_flags):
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
                    if self.geometry is not None:
                        self._record_position(track, camera_id, now, det["box"])
                    if self.target_gids:
                        # Boxes of the selected people for the smooth live player:
                        # streamed once their ID is known, kept until then.
                        box = [round(v, 1) for v in det["box"]]
                        if track.get("emit_live"):
                            self.logger.log_livebox((track["global_id"], camera_id, round(now, 3), *box))
                        elif not track["finalized"]:
                            track.setdefault("hist", []).append((round(now, 3), box))
                    height = det["box"][3] - det["box"][1]
                    if (clean and track.get("life") is not None
                            and now - track["last_life"] >= float(config.get("refresh_interval", 0.4))):
                        track["last_life"] = now
                        life_crop = crop_box(frame, det["box"], copy=False)
                        if crop_preprocess:
                            life_crop, _ = apply_preprocessing(life_crop, config.get("preprocessing"))
                        track["life"].offer(life_crop, item["frame_index"], now, det["box"])
                    if self._needs_crops(track):
                        crop = crop_box(frame, det["box"], copy=False)
                        if crop_preprocess:
                            crop, _ = apply_preprocessing(crop, config.get("preprocessing"))
                        if clean:
                            track["keeper"].offer(crop, item["frame_index"], now, det["box"])
                            track["clean_crops"] += 1
                            track["max_height"] = max(track["max_height"], height)
                        elif track["clean_crops"] == 0:
                            track["fallback"].offer(crop, item["frame_index"], now, det["box"])
                    elif (track.get("emit_live") and clean and height >= min_height
                          and not track["verify_pending"] and now - track["last_verify"] >= verify_every):
                        self._submit_verify(track, crop_box(frame, det["box"], copy=False), now)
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
                gallery_size = len(self.person_gallery.identities)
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
                persons = [t for t in tracks.values() if not t["finalized"] and not t["pending"]]
                for track in tracks.values():
                    track["ended"] = True
                self._submit_persons(persons, camera_id, final_now)
                self._submit_refresh(list(tracks.values()), camera_id, final_now)
            self._apply_due(flush=True)
            self.reid_worker.close()
            for camera_id, tracks in self.active.items():
                for track in tracks.values():
                    if track["global_id"] is not None:
                        self.person_gallery.set_active(track["global_id"], camera_id, False)
            system_rows = sampler.stop()
            elapsed = time.perf_counter() - run_start
            self.logger.write_progress(dict(self._progress_info(watermark, readers, feeds, elapsed,
                                                                gated_total), finished=True))
            self.logger.close()
            configure_opencv_threads(previous_cv_threads)
            if self.mode == "inspection":
                cv2.destroyAllWindows()

        extra = {"person_reid_model": self.person_reid_name,
                 "detector_model": self.detector_name,
                 "track_splits": self.split_count,
                 "seeded_targets": len(self.targets),
                 "paused_seconds": round(self.paused_seconds, 1),
                 "hw_decode_active": {r.camera_id: r.hw_active for r in readers},
                 "decode": decode_info,
                 "reid_worker_error": str(self.reid_worker.error) if self.reid_worker.error else None,
                 **self._execution_info()}
        extra["device"] = extra["detector_device"]
        extra["identity_merge"] = self._merge_identities()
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
                                                 "frame_index", "box", "class_name", "conf")}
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
                identity = self.person_gallery.identities.get(target.get("global_id"))
                upper = clothing_colors(crop)[0] if crop.size else ""
                if identity is not None and upper and not identity.colors:
                    identity.colors[upper] += 3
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
        # Watch a person for a few seconds before deciding (pictures spread over that time describe
        # them far better than their first second); the track is still live, so the "same moment"
        # safety rules keep working. Tracks that end sooner are decided when they end.
        min_seconds = float(self.config.get("min_track_seconds", 0) or 0)
        buffer_steps = self.buffer_steps_by_camera.get(camera_id, self.buffer_steps)
        ended = [t for t in tracks.values() if camera_step - t["last_seen_step"] > buffer_steps]
        # person_id_timing: "early" decides a person's ID after min_track_frames
        # (fast to appear); "at_end" waits until the track ends and uses its best
        # crops over the whole track (more evidence, IDs appear later).
        # An early decision also needs enough CLEAN pictures; otherwise the
        # track waits (and is decided when it ends, marked as weak evidence).
        early = self.config.get("person_id_timing", "early") != "at_end"
        newly_stable = [t for tid, t in tracks.items()
                        if early and tid in seen_ids and not t["finalized"] and not t["pending"]
                        and t["frames_seen"] >= min_frames and self._quality_ok(t)
                        and now - t["first_time"] >= min_seconds]
        ended_persons = [t for t in ended if not t["finalized"] and not t["pending"]]
        for track in ended:
            track["ended"] = True
        self._submit_persons(newly_stable + ended_persons, camera_id, now)
        self._submit_refresh(ended, camera_id, now)
        for track in ended:
            if track["global_id"] is not None:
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
