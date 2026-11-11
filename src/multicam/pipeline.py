"""The multi-camera tracking pipeline.

Flow per processed frame (cameras merged in global timestamp order):
  decode -> preprocess -> detect -> track -> crop scoring -> matching.
People are matched by whole-body Re-ID; cars by plate text first and vehicle
appearance second. User-clicked targets seed the galleries so the people and
cars the user selected keep a consistent global ID across cameras.
"""

import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .config import load_yaml, PROJECT_ROOT
from .detectors import build_detector, StubDetector, YoloOnnxDetector, COCO_CLASSES, VEHICLE_CLASSES
from .trackers import build_tracker
from .reid import build_reid
from .plate_detector import build_plate_detector
from .ocr import build_ocr
from .selection import CropKeeper, crop_box
from .preprocessing import apply_preprocessing
from .matching import Gallery, link_car
from .plate_pipeline import process_car_crops
from .video import CameraReader, merge_cameras, probe_video
from .runlog import RunLogger, STAGES
from .sampler import SystemSampler
from .manifest import build_manifest, write_manifest, set_seeds
from .onnx_backend import physical_cpu_cores
from .registry import (load_registry, get_model, models_of_type, weights_path,
                       refresh_status)

PERSON_ID_START = 1
CAR_ID_START = 1_000_000


def resolve_camera_workers(requested, camera_count, physical_cores):
    """Choose a bounded number of concurrent detector calls for CPU analysis."""
    if camera_count <= 1:
        return 1
    try:
        requested = int(requested or 0)
    except (TypeError, ValueError):
        requested = 0
    if requested <= 0:
        requested = max(1, physical_cores // 2)
    return max(1, min(camera_count, physical_cores, requested))


def resolve_reid_name(registry, name, domain):
    """Resolve 'auto' to the best ready Re-ID model, or return the name/None."""
    if name == "none":
        return None
    if name != "auto":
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


class Pipeline:
    """Run detection, tracking and cross-camera matching over several videos."""

    def __init__(self, config, cameras, targets=None, run_dir=None, registry=None,
                 components=None, progress=None, cancel_event=None, analysis_name=None):
        self.config = dict(config)
        self.config["device"] = "cpu"
        self.cameras = cameras
        self.targets = targets or []
        self.run_dir = Path(run_dir) if run_dir else PROJECT_ROOT / "runs" / time.strftime("%Y%m%d_%H%M%S")
        self.registry = registry or load_registry()
        self.components = components or {}  # stub overrides for the self-test
        self.progress = progress
        self.cancel_event = cancel_event
        self.analysis_name = analysis_name
        self.mode = config.get("mode", "benchmark")
        self.cpu_cores = physical_cpu_cores()
        self.camera_workers = resolve_camera_workers(
            self.config.get("camera_workers", 0), len(cameras), self.cpu_cores)
        configured_threads = int(self.config.get("threads", 0) or 0)
        if configured_threads > 0:
            self.detector_threads = configured_threads
            self.ocr_threads = configured_threads
        elif self.camera_workers > 1:
            self.detector_threads = max(1, self.cpu_cores // (2 * self.camera_workers))
            self.ocr_threads = max(1, self.cpu_cores // 8)
        else:
            self.detector_threads = max(2, self.cpu_cores // 4)
            self.ocr_threads = max(1, self.cpu_cores // 8)
        self.show_trails = False
        self.step = 0
        self.processed = 0
        self.active = {}        # camera_id -> {track_id: track_state}
        self.trackers = {}
        self.logger = None
        self._build_components()

    # ---------------- component setup ----------------
    def _build_components(self):
        """Create detector, trackers, embedders, plate detector and OCR."""
        config = self.config
        registry = self.registry
        for entry in registry["models"].values():
            refresh_status(entry)

        if "detector" in self.components:
            self.detector = self.components["detector"]
        else:
            entry = get_model(registry, config.get("detector", "yolo11n"), model_type="detector")
            detector_config = dict(config)
            detector_config["threads"] = self.detector_threads
            self.detector = build_detector(entry, detector_config)

        # Only the built-in ONNX detector is known to support concurrent Run
        # calls. Keep test stubs and custom components on the original path.
        if not isinstance(self.detector, YoloOnnxDetector):
            self.camera_workers = 1

        for camera in self.cameras:
            self.trackers[camera["id"]] = self.components.get(
                "tracker_factory", lambda: build_tracker(config.get("tracker", "bytetrack"), config))()
            self.active[camera["id"]] = {}

        person_name = resolve_reid_name(registry, config.get("reid", "auto"), "person")
        vehicle_name = resolve_reid_name(registry, config.get("vehicle_reid", "auto"), "vehicle")
        self.person_reid = self.components.get("person_reid")
        if self.person_reid is None and person_name:
            self.person_reid = build_reid(get_model(registry, person_name, "reid", "person"), config, "person")
        self.vehicle_reid = self.components.get("vehicle_reid")
        if self.vehicle_reid is None and vehicle_name and config.get("car_linking") != "plate":
            self.vehicle_reid = build_reid(get_model(registry, vehicle_name, "reid", "vehicle"), config, "vehicle")
        self.person_reid_name = person_name
        self.vehicle_reid_name = vehicle_name

        plate_stage_enabled = bool(config.get("plate_stage_enabled", True))
        self.plate_detector = self.components.get("plate_detector") if plate_stage_enabled else None
        if plate_stage_enabled and self.plate_detector is None:
            entry = get_model(registry, config.get("plate_detector", "plate_yolov8n"), model_type="plate_detector")
            if entry and refresh_status(entry) == "ready":
                try:
                    self.plate_detector = build_plate_detector(entry, config)
                except FileNotFoundError:
                    self.plate_detector = None
        self.ocr = self.components.get("ocr") if plate_stage_enabled else None
        if self.ocr is None and self.plate_detector is not None:
            entry = get_model(registry, config.get("ocr", "paddleocr"), model_type="ocr")
            if entry and refresh_status(entry) == "ready":
                try:
                    ocr_config = dict(config)
                    ocr_config["ocr_threads"] = self.ocr_threads
                    self.ocr = build_ocr(entry, ocr_config)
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
        self.buffer_steps = max(1, int(round(config.get("track_buffer_seconds", 2.0)
                                             * config.get("process_fps", 10))))
        self._seed_targets()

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
        names = [(self.config.get("detector"), "detector", None),
                 (self.config.get("tracker"), "tracker", None),
                 (self.person_reid_name, "reid", "person"),
                 (self.vehicle_reid_name, "reid", "vehicle")]
        if self.config.get("plate_stage_enabled", True):
            names.extend([(self.config.get("plate_detector"), "plate_detector", None),
                          (self.config.get("ocr"), "ocr", None)])
        for name, kind, domain in names:
            if not name:
                continue
            entry = get_model(self.registry, name, model_type=kind, domain=domain)
            if entry:
                used.append(entry)
        return used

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
            "last_frame": item["frame_index"], "last_seen_step": self.step,
            "global_id": None, "finalized": False, "match_result": None,
        }

    def _save_thumb(self, track):
        """Store the track's best crop as a small image so results can show WHO an ID is."""
        best = track["keeper"].best()
        if not best:
            return
        thumbs = self.run_dir / "thumbs"
        thumbs.mkdir(parents=True, exist_ok=True)
        crop = best[0]["crop"]
        height = crop.shape[0]
        if height > 220:
            scale = 220.0 / height
            crop = cv2.resize(crop, (max(1, int(crop.shape[1] * scale)), 220))
        cv2.imwrite(str(thumbs / f"{track['track_key'].replace(':', '_')}.jpg"), crop)

    def _embed(self, embedder, track):
        """Average a track's best crops into one embedding."""
        if embedder is None:
            return None
        crops = [c["crop"] for c in track["keeper"].best()]
        return embedder.embed_track(crops)

    def _match_person_batch(self, tracks, now):
        """Match a batch of ready person tracks to the gallery together."""
        if not tracks:
            return
        batch = []
        for track in tracks:
            embedding = self._embed(self.person_reid, track)
            track["_embedding"] = embedding
            batch.append({"track_key": track["track_key"],
                          "embedding": embedding if embedding is not None else np.zeros(512, np.float32)})
        results = self.person_gallery.match_tracks(batch, tracks[0]["camera"], now)
        for track, result in zip(tracks, results):
            track["global_id"] = result["global_id"]
            track["finalized"] = True
            track["match_result"] = result
            track["low_evidence"] = track["frames_seen"] < self.config.get("min_track_frames", 5)
            self._log_identity(track, result, now)
            self._save_thumb(track)
            self.logger.log_embedding(track["track_key"], track["camera"], "person",
                                      track["last_time"], result["global_id"], None,
                                      track.get("_embedding"))

    def _finalize_car(self, track, now):
        """Read the plate and vehicle embedding of a finished car track, then link."""
        if track["finalized"]:
            return
        embedding = self._embed(self.vehicle_reid, track)
        crops = track["keeper"].best()
        plate = process_car_crops(crops, self.plate_detector, self.ocr, self.config, self.plate_patterns)
        plate_text = plate["corrected_text"] if plate["confident"] else None
        result = link_car(
            {"track_key": track["track_key"], "plate": plate_text, "embedding": embedding},
            self.car_gallery, track["camera"], now,
            mode=self.config.get("car_linking", "plate_then_appearance"),
            vehicle_threshold=self.config.get("vehicle_match_threshold", 0.3),
            margin_threshold=self.config.get("margin_threshold", 0.05),
            plate_max_edits=self.config.get("plate_max_edits", 1),
            look_alikes=self.look_alikes)
        track["global_id"] = result["global_id"]
        track["finalized"] = True
        track["match_result"] = result
        track["low_evidence"] = track["frames_seen"] < self.config.get("min_track_frames", 5)
        track["plate_unreadable"] = not plate["confident"]
        self._log_identity(track, result, now, plate_text=plate["corrected_text"])
        self._log_plate(track, plate)
        self._save_thumb(track)
        self.logger.log_embedding(track["track_key"], track["camera"], track["class_name"],
                                  track["last_time"], result["global_id"], plate_text, embedding)

    def _log_identity(self, track, result, now, plate_text=""):
        """Write one identities.csv row."""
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
        })

    def _log_plate(self, track, plate):
        """Write one plates.csv row, optionally saving the plate crop."""
        crop_file = ""
        if self.config.get("save_crops") and plate.get("plate_crop") is not None:
            crops_dir = self.run_dir / "crops"
            crops_dir.mkdir(parents=True, exist_ok=True)
            crop_file = str(crops_dir / f"{track['track_key'].replace(':', '_')}_plate.jpg")
            cv2.imwrite(crop_file, plate["plate_crop"])
        self.logger.log_plate({
            "track_key": track["track_key"], "camera": track["camera"],
            "raw_text": plate["raw_text"], "corrected_text": plate["corrected_text"],
            "confidence": plate["confidence"], "plate_score": plate["plate_score"],
            "straightness": plate["straightness"], "corners_found": plate["corners_found"],
            "segments_found": plate["segments_found"], "segments_expected": plate["segments_expected"] or "",
            "crop_file": crop_file,
        })

    # ---------------- main loop ----------------
    def _detect_item(self, item, frame_scope):
        """Apply optional frame preprocessing and detect one frame on CPU."""
        timings = {"preprocess": 0.0, "detect": 0.0}
        frame = item["frame"]
        if frame_scope:
            start = time.perf_counter()
            frame, _ = apply_preprocessing(frame, self.config.get("preprocessing"))
            timings["preprocess"] = (time.perf_counter() - start) * 1000
            item["frame"] = frame

        if self.camera_workers == 1 or isinstance(self.detector, StubDetector):
            self.detector.frame_index = item["frame_index"]
        start = time.perf_counter()
        detections = self.detector.detect(frame)
        timings["detect"] = (time.perf_counter() - start) * 1000
        return item, detections, timings

    def _ordered_detections(self, items, frame_scope):
        """Run bounded concurrent detection, yielding results in input order."""
        if self.camera_workers <= 1:
            for item in items:
                yield self._detect_item(item, frame_scope)
            return

        pending = deque()
        source = iter(items)
        with ThreadPoolExecutor(max_workers=self.camera_workers,
                                thread_name_prefix="camera-detect") as executor:
            while True:
                while len(pending) < self.camera_workers:
                    item = next(source, None)
                    if item is None:
                        break
                    future = executor.submit(self._detect_item, item, frame_scope)
                    pending.append(future)
                if not pending:
                    break
                # Futures are consumed in timestamp order even if later frames
                # finish first, so trackers and identity galleries stay ordered.
                yield pending.popleft().result()

    def run(self):
        """Process all cameras and write logs + summary; returns the summary."""
        set_seeds(0)
        config = self.config
        self.logger = RunLogger(self.run_dir)
        sampler = SystemSampler(interval=1.0)
        sampler.start()

        for camera in self.cameras:
            if "info" not in camera:
                camera["info"] = probe_video(camera["path"])
        manifest = build_manifest(config, self.cameras, self.registry, self._model_entries(), self.mode)
        manifest["analysis_name"] = self.analysis_name or self.run_dir.name
        manifest["execution"] = {
            "device": "cpu",
            "camera_workers": self.camera_workers,
            "detector_intra_op_threads": self.detector_threads,
            "ocr_intra_op_threads": self.ocr_threads,
        }
        write_manifest(self.run_dir, manifest)

        readers = [CameraReader(c["id"], c["path"], config.get("process_fps", 10),
                                c.get("start_offset_seconds", 0.0)) for c in self.cameras]
        total_estimate = max(1, sum(r.duration * config.get("process_fps", 10) for r in readers))
        warmup = int(config.get("warmup_frames", 10))
        frame_scope = config.get("preprocessing", {}).get("scope", "crop") == "frame"

        try:
            for item, detections, detection_timings in self._ordered_detections(
                    merge_cameras(readers), frame_scope):
                if self.cancel_event is not None and self.cancel_event.is_set():
                    break
                self.step += 1
                self.processed += 1
                camera_id = item["camera_id"]
                frame = item["frame"]
                now = item["global_timestamp"]
                is_warmup = self.step <= warmup
                timings = {stage: 0.0 for stage in STAGES}
                timings["decode"] = item.get("decode_ms", 0.0)
                timings.update(detection_timings)

                start = time.perf_counter()
                outputs = self.trackers[camera_id].update(detections)
                timings["track"] = (time.perf_counter() - start) * 1000

                start = time.perf_counter()
                seen_ids = set()
                for det in outputs:
                    track_id = det["track_id"]
                    seen_ids.add(track_id)
                    tracks = self.active[camera_id]
                    if track_id not in tracks:
                        tracks[track_id] = self._new_track_state(camera_id, track_id, det, item)
                    track = tracks[track_id]
                    track["frames_seen"] += 1
                    track["last_time"] = now
                    track["last_frame"] = item["frame_index"]
                    track["last_seen_step"] = self.step
                    crop = crop_box(frame, det["box"])
                    if not frame_scope:
                        crop, _ = apply_preprocessing(crop, config.get("preprocessing"))
                    track["keeper"].offer(crop, item["frame_index"], now, det["box"])
                    self.logger.log_track({
                        "camera": camera_id, "frame_index": item["frame_index"],
                        "timestamp": round(now, 3), "class": track["class_name"],
                        "track_key": track["track_key"],
                        "x1": round(det["box"][0], 1), "y1": round(det["box"][1], 1),
                        "x2": round(det["box"][2], 1), "y2": round(det["box"][3], 1),
                        "global_id": track["global_id"] if track["global_id"] is not None else "",
                    })
                timings["crop_score"] = (time.perf_counter() - start) * 1000

                start = time.perf_counter()
                self._matching_step(camera_id, seen_ids, now)
                timings["matching"] = (time.perf_counter() - start) * 1000

                if self.mode == "inspection":
                    start = time.perf_counter()
                    self._draw(frame, camera_id, now)
                    timings["visualization"] = (time.perf_counter() - start) * 1000

                gallery_size = len(self.person_gallery.identities) + len(self.car_gallery.identities)
                active_count = sum(len(t) for t in self.active.values())
                row = {"camera": camera_id, "frame_index": item["frame_index"],
                       "timestamp": round(now, 3), "processed": True, "warmup": is_warmup,
                       "detections": len(detections), "active_tracks": active_count,
                       "gallery_size": gallery_size, "skipped": item.get("skipped", 0)}
                row.update({f"{stage}_ms": round(timings[stage], 3) for stage in STAGES})
                timings["logging"] = self.logger.log_frame(row)
                if self.step % 200 == 0:
                    self.logger.flush_all()
                if self.progress and self.step % 5 == 0:
                    self.progress(self.processed, int(total_estimate))
        finally:
            # Finalize everything still active at the end of the videos.
            final_now = max((t["last_time"] for cam in self.active.values() for t in cam.values()), default=0.0)
            for camera_id, tracks in self.active.items():
                persons = [t for t in tracks.values() if not t["is_vehicle"] and not t["finalized"]]
                self._match_person_batch(persons, final_now)
                for track in list(tracks.values()):
                    if track["is_vehicle"]:
                        start = time.perf_counter()
                        self._finalize_car(track, final_now)
                    if track["global_id"] is not None:
                        gallery = self.car_gallery if track["is_vehicle"] else self.person_gallery
                        gallery.set_active(track["global_id"], camera_id, False)
            system_rows = sampler.stop()
            for row in system_rows:
                self.logger.system.add(row)
            self.logger.flush_all()
            self.logger.close()
            if self.mode == "inspection":
                cv2.destroyAllWindows()

        extra = {"person_reid_model": self.person_reid_name,
                 "vehicle_reid_model": self.vehicle_reid_name,
                 "plate_stage_enabled": self.plate_detector is not None,
                 "ocr_engine": self.config.get("ocr") if self.ocr else None,
                 "seeded_targets": len(self.targets),
                 "device": "cpu", "camera_workers": self.camera_workers,
                 "detector_intra_op_threads": self.detector_threads,
                 "ocr_intra_op_threads": self.ocr_threads}
        summary = self.logger.write_summary(manifest, system_rows, extra)
        if self.progress:
            self.progress(self.processed, int(total_estimate), done=True)
        return summary

    def _matching_step(self, camera_id, seen_ids, now):
        """Handle track stability, expiry and finalization for one frame."""
        tracks = self.active[camera_id]
        ended = [t for tid, t in tracks.items()
                 if self.step - t["last_seen_step"] > self.buffer_steps]
        newly_stable = [t for tid, t in tracks.items()
                        if tid in seen_ids and not t["is_vehicle"] and not t["finalized"]
                        and t["frames_seen"] >= self.config.get("min_track_frames", 5)]
        ended_persons = [t for t in ended if not t["is_vehicle"] and not t["finalized"]]
        self._match_person_batch(newly_stable + ended_persons, now)
        for track in newly_stable:
            if track["global_id"] is not None:
                self.person_gallery.set_active(track["global_id"], camera_id, True)
        for track in ended:
            if track["is_vehicle"]:
                self._finalize_car(track, now)
            if track["global_id"] is not None:
                gallery = self.car_gallery if track["is_vehicle"] else self.person_gallery
                gallery.set_active(track["global_id"], camera_id, False)
            del tracks[track["track_id"]]

    # ---------------- inspection drawing ----------------
    def _draw(self, frame, camera_id, now):
        """Draw boxes and global IDs; key T toggles trails."""
        display = frame.copy()
        for track in self.active[camera_id].values():
            box = track["keeper"].crops[-1]["box"] if track["keeper"].crops else None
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
