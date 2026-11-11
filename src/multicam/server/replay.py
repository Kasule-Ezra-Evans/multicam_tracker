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


def _build_stories(identities, run_id, cameras=None):
    """One plain-language sentence per global ID so results read like a report."""
    names = {c["id"]: c["name"] for c in (cameras or [])}
    grouped = {}
    for row in identities:
        entry = grouped.setdefault(row["global_id"], {
            "id": row["global_id"], "cls": row["class"], "cameras": [], "first": None,
            "last": None, "by": [], "plate": row.get("plate_text") or "", "seeded": False,
            "uncertain": False, "thumb_track": row["track_key"],
        })
        for cam in row["cameras"].split(","):
            if cam and cam not in entry["cameras"]:
                entry["cameras"].append(cam)
        first, last = float(row["first_time"]), float(row["last_time"])
        entry["first"] = first if entry["first"] is None else min(entry["first"], first)
        entry["last"] = last if entry["last"] is None else max(entry["last"], last)
        if row["matched_by"] not in entry["by"]:
            entry["by"].append(row["matched_by"])
        if row.get("plate_text"):
            entry["plate"] = row["plate_text"]
        entry["seeded"] = entry["seeded"] or row.get("seeded_target") == "True"
        entry["uncertain"] = entry["uncertain"] or row.get("uncertain") == "True"
    how = {"plate": "its number plate", "appearance": "how it looks", "new": "first sighting"}
    stories = []
    for entry in grouped.values():
        cams = ", ".join(names.get(c, c) for c in entry["cameras"]) or "?"
        sentence = f"{entry['cls'].capitalize()} #{entry['id']} was seen in {cams} from {entry['first']:.1f}s to {entry['last']:.1f}s."
        if len(entry["cameras"]) > 1:
            sentence += f" Matched across cameras by {' and '.join(how.get(b, b) for b in entry['by'])}."
        if entry["plate"]:
            sentence += f" Plate read as {entry['plate']}."
        if entry["seeded"]:
            sentence += " This is one of the people/cars you clicked."
        if entry["uncertain"]:
            sentence += " The match is uncertain — worth a human check."
        entry["story"] = sentence
        entry["thumb"] = f"/api/runs/{run_id}/thumb/{entry['thumb_track']}"
        stories.append(entry)
    stories.sort(key=lambda e: int(e["id"]))
    return stories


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
    tracks = _read_csv(run_dir / "tracks.csv")
    identities = _read_csv(run_dir / "identities.csv")
    return {
        "run_id": run_id,
        "analysis_name": manifest.get("analysis_name") or run_id,
        "cameras": cameras,
        "config": manifest.get("config", {}),
        "models": manifest.get("models", []),
        "tracks": tracks,
        "identities": identities,
        "stories": _build_stories(identities, run_id, cameras),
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
