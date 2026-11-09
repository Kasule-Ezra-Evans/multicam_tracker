"""Run logging: buffered CSV writers and summary aggregation.

Logs are buffered in memory and flushed in large chunks so disk writes do
not slow down processing; the flush time is counted as the 'logging' stage.
"""

import csv
import json
import time
from pathlib import Path

import numpy as np

FRAME_FIELDS = ["camera", "frame_index", "timestamp", "processed", "warmup",
                "decode_ms", "preprocess_ms", "detect_ms", "track_ms", "crop_score_ms",
                "plate_detect_ms", "ocr_ms", "person_reid_ms", "vehicle_reid_ms",
                "matching_ms", "visualization_ms", "logging_ms",
                "detections", "active_tracks", "gallery_size"]
TRACK_FIELDS = ["camera", "frame_index", "timestamp", "class", "track_key",
                "x1", "y1", "x2", "y2", "global_id"]
IDENTITY_FIELDS = ["track_key", "global_id", "class", "cameras", "first_time", "last_time",
                   "matched_by", "match_distance", "margin", "uncertain", "low_evidence",
                   "plate_unreadable", "plate_text", "seeded_target"]
PLATE_FIELDS = ["track_key", "camera", "raw_text", "corrected_text", "confidence",
                "plate_score", "straightness", "corners_found", "segments_found",
                "segments_expected", "crop_file"]
SYSTEM_FIELDS = ["time", "cpu_percent", "cpu_time_seconds", "ram_mb"]
EMBEDDING_FIELDS = ["track_key", "camera", "class", "time", "global_id", "plate", "embedding"]

STAGES = ["decode", "preprocess", "detect", "track", "crop_score", "plate_detect",
          "ocr", "person_reid", "vehicle_reid", "matching", "visualization", "logging"]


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
        """Buffer one row (missing fields become empty strings)."""
        self.rows.append({key: row.get(key, "") for key in self.fields})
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
            self._writer = csv.DictWriter(self._file, fieldnames=self.fields)
            self._writer.writeheader()
        self._writer.writerows(self.rows)
        self._file.flush()
        self.rows = []
        return (time.perf_counter() - start) * 1000.0

    def close(self):
        """Flush and close the file."""
        self.flush()
        if self._file is not None:
            self._file.close()
            self._file = None


class RunLogger:
    """All CSV logs of one run, plus summary.json aggregation."""

    def __init__(self, run_dir):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.frames = CsvBuffer(self.run_dir / "frames.csv", FRAME_FIELDS)
        self.tracks = CsvBuffer(self.run_dir / "tracks.csv", TRACK_FIELDS)
        self.identities = CsvBuffer(self.run_dir / "identities.csv", IDENTITY_FIELDS, chunk_rows=500)
        self.plates = CsvBuffer(self.run_dir / "plates.csv", PLATE_FIELDS, chunk_rows=500)
        self.system = CsvBuffer(self.run_dir / "system.csv", SYSTEM_FIELDS, chunk_rows=500)
        self.embeddings = CsvBuffer(self.run_dir / "track_embeddings.csv", EMBEDDING_FIELDS, chunk_rows=500)
        self.processed_rows = []   # kept for summary statistics
        self.identity_rows = []
        self.plate_rows = []
        self.wall_start = time.perf_counter()

    def log_frame(self, row):
        """Buffer one frames.csv row and remember processed rows for stats."""
        if row.get("processed"):
            self.processed_rows.append(row)
        return self.frames.add(row)

    def log_track(self, row):
        """Buffer one tracks.csv row."""
        return self.tracks.add(row)

    def log_identity(self, row):
        """Buffer one identities.csv row."""
        self.identity_rows.append(row)
        return self.identities.add(row)

    def log_plate(self, row):
        """Buffer one plates.csv row."""
        self.plate_rows.append(row)
        return self.plates.add(row)

    def log_embedding(self, track_key, camera, object_class, time_s, global_id, plate, embedding):
        """Store a track's embedding so threshold sweeps can re-run linking offline."""
        vector = ";".join(f"{v:.6f}" for v in embedding) if embedding is not None else ""
        return self.embeddings.add({
            "track_key": track_key, "camera": camera, "class": object_class,
            "time": round(float(time_s), 3), "global_id": global_id,
            "plate": plate or "", "embedding": vector,
        })

    def flush_all(self):
        """Flush every buffer; returns total logging milliseconds."""
        return sum(buffer.flush() for buffer in
                   (self.frames, self.tracks, self.identities, self.plates, self.system, self.embeddings))

    def close(self):
        """Flush and close every log file."""
        for buffer in (self.frames, self.tracks, self.identities, self.plates, self.system, self.embeddings):
            buffer.close()

    def write_summary(self, manifest, system_rows, extra=None):
        """Aggregate performance metrics into summary.json and return it."""
        wall_seconds = time.perf_counter() - self.wall_start
        rows = [r for r in self.processed_rows if not r.get("warmup")]
        all_rows = self.processed_rows

        def stats(values):
            """mean / median / p95 / max of a list of numbers."""
            if not values:
                return {"mean": 0.0, "median": 0.0, "p95": 0.0, "max": 0.0}
            array = np.asarray(values, dtype=np.float64)
            return {
                "mean": round(float(array.mean()), 3),
                "median": round(float(np.median(array)), 3),
                "p95": round(float(np.percentile(array, 95)), 3),
                "max": round(float(array.max()), 3),
            }

        latency = [sum(float(r.get(f"{stage}_ms", 0) or 0) for stage in STAGES) for r in rows]
        per_stage = {stage: stats([float(r.get(f"{stage}_ms", 0) or 0) for r in rows])
                     for stage in STAGES}
        frames_read = len(all_rows) + sum(int(r.get("skipped", 0) or 0) for r in all_rows)
        video_seconds = float((manifest.get("video_total_duration_seconds") or 0.0))
        cpu_times = [r.get("cpu_time_seconds", 0) for r in system_rows]
        ram_values = [r.get("ram_mb", 0) for r in system_rows]
        per_camera = {}
        for row in all_rows:
            per_camera.setdefault(row["camera"], 0)
            per_camera[row["camera"]] += 1
        camera_fps = {}
        for camera, count in per_camera.items():
            duration = next((v.get("duration_seconds", 0) for v in manifest.get("videos", [])
                             if v.get("camera_id") == camera), 0)
            camera_fps[camera] = round(count / duration, 3) if duration else 0.0

        summary = {
            "mode": manifest.get("mode"),
            "timings_include_display_overhead": manifest.get("mode") == "inspection",
            "wall_clock_seconds": round(wall_seconds, 3),
            "process_cpu_time_seconds": round(max(cpu_times) if cpu_times else 0.0, 3),
            "frames_read": frames_read,
            "frames_processed": len(all_rows),
            "frames_skipped": frames_read - len(all_rows),
            "warmup_frames_excluded": len(all_rows) - len(rows),
            "throughput_fps": round(len(all_rows) / wall_seconds, 3) if wall_seconds > 0 else 0.0,
            "throughput_fps_per_camera": camera_fps,
            "real_time_factor": round(wall_seconds / video_seconds, 4) if video_seconds > 0 else None,
            "latency_ms": stats(latency),
            "stage_ms": per_stage,
            "cpu_percent_over_time": [r.get("cpu_percent", 0) for r in system_rows],
            "ram_mb_over_time": ram_values,
            "peak_ram_mb": round(max(ram_values), 2) if ram_values else 0.0,
            "active_tracks_max": max((int(r.get("active_tracks", 0) or 0) for r in all_rows), default=0),
            "gallery_size_max": max((int(r.get("gallery_size", 0) or 0) for r in all_rows), default=0),
            "global_ids": len({r["global_id"] for r in self.identity_rows}),
            "tracks": len(self.identity_rows),
            "models": manifest.get("models", []),
        }
        if extra:
            summary.update(extra)
        with open(self.run_dir / "summary.json", "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
        return summary