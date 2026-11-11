"""Run manifest: everything needed to reproduce and interpret a run."""

import json
import platform
import random
import sys
import time
from pathlib import Path

import psutil

from . import __version__
from .registry import sha256_of, weights_path


def library_versions():
    """Versions of the libraries that matter for reproducibility."""
    versions = {}
    for name in ("numpy", "opencv-python", "scipy", "torch", "torchvision",
                 "ultralytics", "boxmot", "fastapi", "psutil", "motmetrics", "yaml"):
        try:
            from importlib.metadata import version
            versions[name] = version(name)
        except Exception:
            versions[name] = "not installed"
    return versions


def build_manifest(config, cameras, registry, model_entries, mode=None):
    """Collect configuration, machine info, video info and model provenance."""
    videos = []
    for camera in cameras:
        info = dict(camera.get("info") or {})
        videos.append({
            "camera_id": camera["id"],
            "name": camera.get("name", camera["id"]),
            "path": str(camera.get("path", "")),
            "start_offset_seconds": camera.get("start_offset_seconds", 0.0),
            # Wall-clock time of the first frame (ISO 8601) when known, so results
            # can show clock times; None means "time into the clip".
            "recording_start": camera.get("recording_start"),
            "recording_start_source": camera.get("recording_start_source"),
            "detector_imgsz": camera.get("imgsz"),  # per-camera override (None = global)
            **info,
        })
    models = []
    for entry in model_entries:
        path = weights_path(entry)
        models.append({
            "name": entry["name"],
            "type": entry.get("type"),
            "domain": entry.get("domain"),
            "status": entry.get("status"),
            "trained_on": entry.get("trained_on"),
            "source": entry.get("url") or entry.get("notes", ""),
            "weight_file": str(path) if path else None,
            "sha256": sha256_of(path) if path else None,
            "size_mb": entry.get("size_mb"),
            "params": entry.get("params"),
        })
    return {
        "toolkit_version": __version__,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": mode or config.get("mode"),
        "config": config,
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "cpu": platform.processor() or platform.machine(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "total_ram_gb": round(psutil.virtual_memory().total / 1e9, 2),
        "threads": config.get("threads"),
        "device": config.get("device"),
        "libraries": library_versions(),
        "seeds": {"python": 0, "numpy": 0},
        "videos": videos,
        "video_total_duration_seconds": round(sum(v.get("duration_seconds", 0) for v in videos), 3),
        "models": models,
    }


def write_manifest(run_dir, manifest):
    """Write manifest.json into the run folder."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "manifest.json", "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)


def set_seeds(seed=0):
    """Fix random seeds so repeated runs are comparable."""
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass