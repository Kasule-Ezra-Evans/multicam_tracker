"""Run logging: a background CSV writer, streaming statistics and summary.json.

Design goals (long multi-camera runs on a laptop):
* The analysis thread never formats CSV text, serializes embeddings or writes
  JPEGs; it only enqueues small Python objects. A writer thread does the I/O.
* Statistics are accumulated as compact numeric columns, not by keeping every
  frame dict in memory for the whole run.
* progress.json and system.csv are written DURING the run so a long job can be
  diagnosed (and a live viewer can follow it) before it finishes.
"""

import csv
import json
import queue
import threading
import time
from array import array
from pathlib import Path

import cv2
import numpy as np

FRAME_FIELDS = ["camera", "frame_index", "timestamp", "processed", "warmup", "gated", "motion",
                "skipped", "decode_ms", "preprocess_ms", "detect_ms", "queue_wait_ms", "track_ms",
                "crop_score_ms", "plate_detect_ms", "ocr_ms", "person_reid_ms", "vehicle_reid_ms",
                "matching_ms", "visualization_ms", "logging_ms",
                "detections", "active_tracks", "gallery_size", "reid_backlog"]
TRACK_FIELDS = ["camera", "frame_index", "timestamp", "class", "track_key",
                "x1", "y1", "x2", "y2", "global_id"]
IDENTITY_FIELDS = ["track_key", "global_id", "class", "cameras", "first_time", "last_time",
                   "matched_by", "match_distance", "margin", "uncertain", "low_evidence",
                   "plate_unreadable", "plate_text", "seeded_target", "upper_color", "lower_color"]
PLATE_FIELDS = ["track_key", "camera", "raw_text", "corrected_text", "confidence",
                "plate_score", "straightness", "corners_found", "segments_found",
                "segments_expected", "crop_file"]
SYSTEM_FIELDS = ["time", "cpu_percent", "cpu_time_seconds", "ram_mb"]
EMBEDDING_FIELDS = ["track_key", "camera", "class", "time", "global_id", "plate", "embedding"]
JOB_FIELDS = ["kind", "tracks", "crops", "queued_ms", "person_reid_ms", "vehicle_reid_ms",
              "plate_detect_ms", "ocr_ms", "total_ms"]

# Per-frame stage columns. Which ones are on the serial analysis path:
#   queue_wait, track, crop_score, matching, logging, visualization
# Which ones run in parallel elsewhere (they overlap, so never sum them):
#   decode + preprocess (camera reader threads), detect (detector workers),
#   person_reid / vehicle_reid / plate_detect / ocr (Re-ID worker; logged on the
#   frame at which their results were applied).
STAGES = ["decode", "preprocess", "detect", "queue_wait", "track", "crop_score", "plate_detect",
          "ocr", "person_reid", "vehicle_reid", "matching", "visualization", "logging"]
SERIAL_STAGES = ["queue_wait", "track", "crop_score", "matching", "visualization", "logging"]


class CsvBuffer:
    """Collect rows in memory and write them in chunks."""

    def __init__(self, path, fields, chunk_rows=2000):
        self.path = Path(path)
        self.fields = fields
        self.chunk_rows = chunk_rows
        self.rows = []
        self._file = None
        self._writer = None

    def add(self, row):
        """Buffer one row: a dict (missing fields -> "") or a sequence in field order."""
        if isinstance(row, dict):
            row = [row.get(key, "") for key in self.fields]
        self.rows.append(row)
        if len(self.rows) >= self.chunk_rows:
            return self.flush()
        return 0.0

    def flush(self):
        """Write buffered rows; returns milliseconds spent writing."""
        if not self.rows:
            return 0.0
        start = time.perf_counter()
        if self._file is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._file = open(self.path, "w", newline="", encoding="utf-8")
            self._writer = csv.writer(self._file)
            self._writer.writerow(self.fields)
        self._writer.writerows(self.rows)
        self._file.flush()
        self.rows = []
        return (time.perf_counter() - start) * 1000.0

    def close(self):
        """Flush and close the file (creating it with a header if empty)."""
        if self._file is None and not self.rows:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "w", newline="", encoding="utf-8") as handle:
                csv.writer(handle).writerow(self.fields)
            return
        self.flush()
        if self._file is not None:
            self._file.close()
            self._file = None


class _StageStats:
    """Columnar per-frame numbers for summary statistics (float32, compact)."""

    def __init__(self):
        self.columns = {stage: array("f") for stage in STAGES}
        self.serial = array("f")
        self.rows = 0
        self.warmup_rows = 0
        self.gated_rows = 0
        self.per_camera = {}
        self.skipped = 0
        self.active_max = 0
        self.gallery_max = 0
        self.watermark = {}

    def add(self, row):
        camera = row.get("camera")
        self.per_camera[camera] = self.per_camera.get(camera, 0) + 1
        self.skipped += int(row.get("skipped", 0) or 0)
        self.active_max = max(self.active_max, int(row.get("active_tracks", 0) or 0))
        self.gallery_max = max(self.gallery_max, int(row.get("gallery_size", 0) or 0))
        try:
            self.watermark[camera] = max(self.watermark.get(camera, 0.0), float(row.get("timestamp", 0.0)))
        except (TypeError, ValueError):
            pass
        if row.get("gated"):
            self.gated_rows += 1
        if row.get("warmup"):
            self.warmup_rows += 1
            return
        self.rows += 1
        serial = 0.0
        for stage in STAGES:
            value = float(row.get(f"{stage}_ms", 0) or 0)
            self.columns[stage].append(value)
            if stage in SERIAL_STAGES:
                serial += value
        self.serial.append(serial)


def _stats(values):
    """mean / median / p95 / max of a numeric column."""
    if len(values) == 0:
        return {"mean": 0.0, "median": 0.0, "p95": 0.0, "max": 0.0}
    data = np.frombuffer(values, dtype=np.float32).astype(np.float64) \
        if isinstance(values, array) else np.asarray(values, dtype=np.float64)
    return {
        "mean": round(float(data.mean()), 3),
        "median": round(float(np.median(data)), 3),
        "p95": round(float(np.percentile(data, 95)), 3),
        "max": round(float(data.max()), 3),
    }


class RunLogger:
    """All logs of one run, written by a background thread, plus summary.json."""

    def __init__(self, run_dir, async_io=True, max_pending=50000):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.frames = CsvBuffer(self.run_dir / "frames.csv", FRAME_FIELDS)
        self.tracks = CsvBuffer(self.run_dir / "tracks.csv", TRACK_FIELDS, chunk_rows=5000)
        # Small chunks: the live run view shows new people within seconds.
        self.identities = CsvBuffer(self.run_dir / "identities.csv", IDENTITY_FIELDS, chunk_rows=20)
        self.plates = CsvBuffer(self.run_dir / "plates.csv", PLATE_FIELDS, chunk_rows=200)
        self.system = CsvBuffer(self.run_dir / "system.csv", SYSTEM_FIELDS, chunk_rows=30)
        self.embeddings = CsvBuffer(self.run_dir / "track_embeddings.csv", EMBEDDING_FIELDS, chunk_rows=200)
        self.jobs = CsvBuffer(self.run_dir / "jobs.csv", JOB_FIELDS, chunk_rows=200)
        self._buffers = {"frame": self.frames, "track": self.tracks, "identity": self.identities,
                         "plate": self.plates, "system": self.system, "embedding": self.embeddings,
                         "job": self.jobs}
        self.stats = _StageStats()
        self.identity_count = 0
        self.global_ids = set()
        self.plate_count = 0
        self.system_rows = []
        self.job_totals = {key: 0.0 for key in ("person_reid_ms", "vehicle_reid_ms",
                                                "plate_detect_ms", "ocr_ms", "total_ms")}
        self.job_count = 0
        self.wall_start = time.perf_counter()
        self.writer_busy_ms = 0.0
        self._async = bool(async_io)
        self._emb_bin = None
        self._emb_idx = None
        self._live_boxes = None
        self._closed = False
        self._error = None
        if self._async:
            self._queue = queue.Queue(maxsize=max_pending)
            self._thread = threading.Thread(target=self._writer_loop, name="run-writer", daemon=True)
            self._thread.start()

    # ------------------------------------------------------------ writer
    def _submit(self, op):
        if self._async:
            self._queue.put(op)
        else:
            self._apply(op)
        return 0.0

    def _apply(self, op):
        kind = op[0]
        if kind in self._buffers:
            row = op[1]
            if kind == "embedding" and isinstance(row, dict) and isinstance(row.get("embedding"), np.ndarray):
                # Binary copy for fast search ("find more like this"): float32
                # rows in embeddings.f32, one line per row in embeddings_index.csv.
                vector = row["embedding"].astype(np.float32)
                if self._emb_bin is None:
                    self._emb_bin = open(self.run_dir / "embeddings.f32", "wb")
                    self._emb_idx = open(self.run_dir / "embeddings_index.csv", "w", newline="", encoding="utf-8")
                    self._emb_idx.write("track_key,class,global_id,dim\n")
                self._emb_bin.write(vector.tobytes())
                self._emb_idx.write(f"{row['track_key']},{row['class']},{row['global_id']},{vector.size}\n")
                row = dict(row)
                row["embedding"] = ";".join(f"{v:.6f}" for v in row["embedding"].tolist())
            self._buffers[kind].add(row)
        elif kind == "livebox":
            if self._live_boxes is None:
                self._live_boxes = open(self.run_dir / "live_boxes.csv", "a", encoding="utf-8")
            self._live_boxes.write(",".join(str(v) for v in op[1]) + "\n")
            self._live_boxes.flush()
        elif kind == "image":
            _, path, image = op
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), image)
        elif kind == "json":
            _, path, payload = op
            temp = Path(str(path) + ".tmp")
            temp.write_text(json.dumps(payload, indent=1), encoding="utf-8")
            temp.replace(path)
        elif kind == "flush":
            for buffer in self._buffers.values():
                buffer.flush()
            for handle in (self._emb_bin, self._emb_idx):
                if handle is not None:
                    handle.flush()

    def _writer_loop(self):
        while True:
            op = self._queue.get()
            if op is None:
                break
            start = time.perf_counter()
            try:
                self._apply(op)
            except Exception as error:  # never kill the run for a log write
                self._error = error
            self.writer_busy_ms += (time.perf_counter() - start) * 1000.0

    def pending(self):
        """Operations waiting for the writer thread."""
        return self._queue.qsize() if self._async else 0

    # ------------------------------------------------------------ logging API
    def log_frame(self, row):
        """Record one processed frame (stats now, CSV row on the writer)."""
        if row.get("processed"):
            self.stats.add(row)
        return self._submit(("frame", row))

    def log_track(self, row):
        return self._submit(("track", row))

    def log_identity(self, row):
        self.identity_count += 1
        self.global_ids.add(row.get("global_id"))
        return self._submit(("identity", row))

    def log_plate(self, row):
        self.plate_count += 1
        return self._submit(("plate", row))

    def log_system(self, row):
        self.system_rows.append(row)
        return self._submit(("system", row))

    def log_job(self, row):
        self.job_count += 1
        for key in self.job_totals:
            self.job_totals[key] += float(row.get(key, 0) or 0)
        return self._submit(("job", row))

    def log_embedding(self, track_key, camera, object_class, time_s, global_id, plate, embedding):
        """Store a track's embedding so threshold sweeps can re-run linking offline."""
        return self._submit(("embedding", {
            "track_key": track_key, "camera": camera, "class": object_class,
            "time": round(float(time_s), 3), "global_id": global_id,
            "plate": plate or "",
            "embedding": np.asarray(embedding, dtype=np.float32) if embedding is not None else "",
        }))

    def log_livebox(self, row):
        """One box of a selected person: (global_id, camera, t, x1, y1, x2, y2)."""
        return self._submit(("livebox", row))

    def save_image(self, path, image):
        """Write a JPEG/PNG on the writer thread."""
        return self._submit(("image", path, image))

    def write_progress(self, payload):
        """Atomically replace progress.json (live run state)."""
        return self._submit(("json", self.run_dir / "progress.json", payload))

    def flush_all(self):
        """Ask the writer to flush every CSV buffer."""
        return self._submit(("flush",))

    def close(self):
        """Drain the writer and close every log file."""
        if self._closed:
            return
        self._closed = True
        if self._async:
            self._queue.put(None)
            self._thread.join()
        for buffer in self._buffers.values():
            buffer.close()
        for handle in (self._emb_bin, self._emb_idx, self._live_boxes):
            if handle is not None:
                handle.close()

    # ------------------------------------------------------------ summary
    def write_summary(self, manifest, system_rows=None, extra=None):
        """Aggregate performance metrics into summary.json and return it."""
        wall_seconds = time.perf_counter() - self.wall_start
        stats = self.stats
        system_rows = system_rows or self.system_rows
        frames_processed = stats.rows + stats.warmup_rows
        frames_read = frames_processed + stats.skipped
        video_seconds = float((manifest.get("video_total_duration_seconds") or 0.0))
        cpu_times = [r.get("cpu_time_seconds", 0) for r in system_rows]
        ram_values = [r.get("ram_mb", 0) for r in system_rows]
        durations = {v.get("camera_id"): v.get("duration_seconds", 0) for v in manifest.get("videos", [])}
        camera_fps = {camera: round(count / durations[camera], 3) if durations.get(camera) else 0.0
                      for camera, count in stats.per_camera.items()}
        timeline = {camera: round(mark / wall_seconds, 4) if wall_seconds > 0 else 0.0
                    for camera, mark in stats.watermark.items()}
        longest = max((v.get("duration_seconds", 0) or 0 for v in manifest.get("videos", [])), default=0)

        summary = {
            "mode": manifest.get("mode"),
            "timings_include_display_overhead": manifest.get("mode") == "inspection",
            "wall_clock_seconds": round(wall_seconds, 3),
            "process_cpu_time_seconds": round(max(cpu_times) if cpu_times else 0.0, 3),
            "frames_read": frames_read,
            "frames_processed": frames_processed,
            "frames_skipped": stats.skipped,
            "frames_motion_gated": stats.gated_rows,
            "warmup_frames_excluded": stats.warmup_rows,
            "throughput_fps": round(frames_processed / wall_seconds, 3) if wall_seconds > 0 else 0.0,
            "throughput_fps_per_camera": camera_fps,
            # Wall time / SUM of all camera durations (legacy aggregate metric).
            "real_time_factor": round(wall_seconds / video_seconds, 4) if video_seconds > 0 else None,
            # Media seconds each camera advanced per wall second (1.0 = real time).
            "timeline_speed_per_camera": timeline,
            "timeline_speed": round(longest / wall_seconds, 4) if wall_seconds > 0 and longest else None,
            "latency_definition": "serial analysis-thread ms per frame "
                                  "(queue_wait + track + crop_score + matching + logging)",
            "latency_ms": _stats(stats.serial),
            "stage_ms": {stage: _stats(stats.columns[stage]) for stage in STAGES},
            "reid_worker": {"jobs": self.job_count,
                            **{key: round(value, 1) for key, value in self.job_totals.items()}},
            "writer_busy_ms": round(self.writer_busy_ms, 1),
            "cpu_percent_over_time": [r.get("cpu_percent", 0) for r in system_rows],
            "ram_mb_over_time": ram_values,
            "peak_ram_mb": round(max(ram_values), 2) if ram_values else 0.0,
            "active_tracks_max": stats.active_max,
            "gallery_size_max": stats.gallery_max,
            "global_ids": len(self.global_ids),
            "tracks": self.identity_count,
            "models": manifest.get("models", []),
        }
        if self._error is not None:
            summary["log_writer_error"] = str(self._error)
        if extra:
            summary.update(extra)
        with open(self.run_dir / "summary.json", "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
        return summary
