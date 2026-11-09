"""Build the replay payload from a run folder's logs (no models run here)."""

import csv
import json
from pathlib import Path


def _read_csv(path):
    """Read a CSV file into a list of dicts (empty list when missing)."""
    path = Path(path)
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _read_json(path):
    """Read a JSON file or return None."""
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def load_replay(run_dir, run_id):
    """Assemble everything the browser replay viewer needs."""
    run_dir = Path(run_dir)
    manifest = _read_json(run_dir / "manifest.json") or {}
    summary = _read_json(run_dir / "summary.json")
    cameras = []
    for video in manifest.get("videos", []):
        cameras.append({
            "id": video["camera_id"], "name": video.get("name", video["camera_id"]),
            "width": video.get("width"), "height": video.get("height"),
            "fps": video.get("fps"), "duration": video.get("duration_seconds", 0),
            "start_offset": video.get("start_offset_seconds", 0.0),
            "video_url": f"/api/runs/{run_id}/video/{video['camera_id']}",
        })
    return {
        "run_id": run_id,
        "cameras": cameras,
        "config": manifest.get("config", {}),
        "models": manifest.get("models", []),
        "tracks": _read_csv(run_dir / "tracks.csv"),
        "identities": _read_csv(run_dir / "identities.csv"),
        "plates": _read_csv(run_dir / "plates.csv"),
        "frames": _read_csv(run_dir / "frames.csv"),
        "system": _read_csv(run_dir / "system.csv"),
        "summary": summary,
    }


def video_path_for_camera(run_dir, camera_id):
    """Return the on-disk video path of a camera in a run's manifest."""
    manifest = _read_json(Path(run_dir) / "manifest.json") or {}
    for video in manifest.get("videos", []):
        if video["camera_id"] == camera_id:
            return video.get("path")
    return None