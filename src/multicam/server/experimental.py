"""Experimental investigation features (hidden behind a switch in the UI).

  head counts      people per camera over time (from the run index)
  zones            a polygon drawn on a camera; who entered and for how long,
                   flagging anyone who stayed longer than a limit (loitering)
  floor plan       a plan image with camera positions; a case's route drawn on it
  focused re-run   re-analyse only the minutes around one person's sightings,
                   at higher detail, seeded with their appearance

All of it reads the per-run index; nothing re-decodes video except the
focused re-run, which only decodes the chosen time windows.
"""

import json
import time
import uuid
from pathlib import Path

import numpy as np
from fastapi import Body, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from ..config import PROJECT_ROOT
from ..runindex import get_index

PLAN_DIR = PROJECT_ROOT / "data" / "floorplan"


def _points_inside(points, polygon):
    """Vectorised point-in-polygon (ray casting) for N points."""
    x, y = points[:, 0], points[:, 1]
    inside = np.zeros(len(points), bool)
    px, py = polygon[:, 0], polygon[:, 1]
    j = len(polygon) - 1
    for i in range(len(polygon)):
        crosses = ((py[i] > y) != (py[j] > y)) & \
            (x < (px[j] - px[i]) * (y - py[i]) / ((py[j] - py[i]) + 1e-12) + px[i])
        inside ^= crosses
        j = i
    return inside


def register(app, runs_dir, jobs, workspace):
    def index_of(run_id):
        run_dir = (runs_dir / run_id).resolve()
        if runs_dir.resolve() not in run_dir.parents or not run_dir.exists():
            raise HTTPException(404, "Unknown run")
        try:
            return get_index(run_dir)
        except FileNotFoundError as error:
            raise HTTPException(409, str(error))

    # ---------------- head counts ----------------
    @app.get("/api/runs/{run_id}/counts")
    def counts(run_id: str, bucket: float = 30.0, cls: str = "person"):
        """Distinct people (or vehicles) per camera per time bucket."""
        index = index_of(run_id)
        bucket = max(1.0, float(bucket))
        clause = "cls = 'person'" if cls == "person" else "cls != 'person'"
        rows = index.query(f"SELECT camera, CAST(t / ? AS INTEGER), COUNT(DISTINCT track_key) FROM tracks "
                           f"WHERE {clause} GROUP BY camera, CAST(t / ? AS INTEGER)", (bucket, bucket))
        series = {}
        for camera, slot, count in rows:
            series.setdefault(camera, []).append([slot * bucket, count])
        for values in series.values():
            values.sort()
        return {"bucket": bucket, "series": series, "cameras": index.cameras}

    # ---------------- zones & loitering ----------------
    def zones_path(run_id):
        return runs_dir / run_id / "zones.json"

    def load_zones(run_id):
        path = zones_path(run_id)
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []

    @app.get("/api/runs/{run_id}/zones")
    def list_zones(run_id: str):
        index_of(run_id)
        return load_zones(run_id)

    @app.post("/api/runs/{run_id}/zones")
    def add_zone(run_id: str, request: dict = Body(...)):
        """points: [[x, y], ...] as fractions (0-1) of the picture."""
        index = index_of(run_id)
        points = request.get("points") or []
        if len(points) < 3 or request.get("camera") not in index.cameras:
            raise HTTPException(400, "Draw at least 3 points on one camera.")
        zone = {"id": uuid.uuid4().hex[:8], "name": str(request.get("name") or "Zone")[:60],
                "camera": request["camera"], "points": [[float(x), float(y)] for x, y in points],
                "loiter_seconds": float(request.get("loiter_seconds") or 120)}
        zones = load_zones(run_id) + [zone]
        zones_path(run_id).write_text(json.dumps(zones, indent=1), encoding="utf-8")
        return zone

    @app.delete("/api/runs/{run_id}/zones/{zone_id}")
    def delete_zone(run_id: str, zone_id: str):
        zones = [z for z in load_zones(run_id) if z["id"] != zone_id]
        zones_path(run_id).write_text(json.dumps(zones, indent=1), encoding="utf-8")
        return {"ok": True}

    @app.get("/api/runs/{run_id}/zones/{zone_id}/report")
    def zone_report(run_id: str, zone_id: str):
        """Who stood in the zone (feet = bottom-centre of the box), for how long."""
        index = index_of(run_id)
        zone = next((z for z in load_zones(run_id) if z["id"] == zone_id), None)
        if zone is None:
            raise HTTPException(404, "Unknown zone")
        camera = index.cameras[zone["camera"]]
        width, height = float(camera.get("width") or 1920), float(camera.get("height") or 1080)
        rows = index.query("SELECT track_key, t, x1, y2, x2 FROM tracks WHERE camera = ? ORDER BY track_key, t",
                           (zone["camera"],))
        if not rows:
            return {"zone": zone, "people": []}
        keys = [r[0] for r in rows]
        data = np.array([[r[1], (r[2] + r[4]) / 2 / width, r[3] / height] for r in rows], dtype=float)
        inside = _points_inside(data[:, 1:], np.array(zone["points"], dtype=float))
        _, owner = index.membership()
        identities = index.identities()
        visits = {}
        previous_key, previous_t, previous_in = None, None, False
        for key, t, is_in in zip(keys, data[:, 0].tolist(), inside.tolist()):
            gid = owner.get(key)
            if gid is None:
                previous_key = key
                continue
            entry = visits.setdefault(gid, {"seconds": 0.0, "entries": 0, "first": None, "last": None, "track": key})
            if is_in:
                if not (previous_key == key and previous_in):
                    entry["entries"] += 1
                elif previous_t is not None:
                    entry["seconds"] += min(2.0, t - previous_t)  # gaps longer than 2 s are not counted
                entry["first"] = t if entry["first"] is None else min(entry["first"], t)
                entry["last"] = t if entry["last"] is None else max(entry["last"], t)
            previous_key, previous_t, previous_in = key, t, bool(is_in)
        people = []
        for gid, entry in visits.items():
            if not entry["entries"]:
                continue
            people.append({"global_id": int(gid), "seconds_inside": round(float(entry["seconds"]), 1),
                           "entries": int(entry["entries"]), "first": float(entry["first"]),
                           "last": float(entry["last"]),
                           "loitering": bool(entry["seconds"] >= zone["loiter_seconds"]),
                           "class": identities[entry["track"]]["cls"], "thumb": index.thumb_url(entry["track"])})
        people.sort(key=lambda p: -p["seconds_inside"])
        return {"zone": zone, "people": people}

    # ---------------- floor plan ----------------
    @app.get("/api/floorplan")
    def get_plan():
        meta = PLAN_DIR / "plan.json"
        info = json.loads(meta.read_text(encoding="utf-8")) if meta.exists() else {"image": None, "cameras": {}}
        info["image_url"] = "/api/floorplan/image" if info.get("image") else None
        return info

    @app.post("/api/floorplan/image")
    async def upload_plan(file: UploadFile = File(...)):
        suffix = Path(file.filename or "plan.png").suffix.lower()
        if suffix not in (".png", ".jpg", ".jpeg", ".webp"):
            raise HTTPException(400, "Use a PNG or JPEG picture of the floor plan or site map.")
        PLAN_DIR.mkdir(parents=True, exist_ok=True)
        for old in PLAN_DIR.glob("image.*"):
            old.unlink()
        target = PLAN_DIR / f"image{suffix}"
        target.write_bytes(await file.read())
        info = get_plan()
        info["image"] = target.name
        info.pop("image_url", None)
        (PLAN_DIR / "plan.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
        return get_plan()

    @app.get("/api/floorplan/image")
    def plan_image():
        info = get_plan()
        if not info.get("image"):
            raise HTTPException(404, "No floor plan uploaded")
        return FileResponse(PLAN_DIR / info["image"])

    @app.put("/api/floorplan/cameras")
    def place_cameras(request: dict = Body(...)):
        """{camera_id: [x, y]} as fractions of the plan image."""
        info = get_plan()
        info["cameras"] = {str(k): [float(v[0]), float(v[1])] for k, v in (request or {}).items()}
        info.pop("image_url", None)
        PLAN_DIR.mkdir(parents=True, exist_ok=True)
        (PLAN_DIR / "plan.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
        return get_plan()

    # ---------------- focused re-analysis ----------------
    @app.post("/api/runs/{run_id}/refine/{gid}")
    def refine(run_id: str, gid: int, request: dict = Body(default={})):
        """Re-analyse only the minutes around one person's sightings, in more detail.

        Every camera is re-read in those windows (the person may have been missed
        elsewhere), at higher frames/s and picture size, seeded with their
        appearance so they keep one ID.
        """
        index = index_of(run_id)
        case = index.case(gid)
        if not case or not case["segments"]:
            raise HTTPException(404, "Nobody to refine")
        margin = float(request.get("margin_seconds", 20))
        windows = []
        for segment in sorted(case["segments"], key=lambda s: s["start"]):
            start, end = max(0.0, segment["start"] - margin), segment["end"] + margin
            if windows and start <= windows[-1][1]:
                windows[-1][1] = max(windows[-1][1], end)
            else:
                windows.append([start, end])
        keys = [t["track_key"] for t in case["tracks"] if t["review"] != "rejected"]
        vectors = [index.vector_for(k) for k in keys]
        vectors = [v for is_person, v in vectors if v is not None]
        if not vectors:
            raise HTTPException(409, "No appearance data to seed the re-analysis")
        mean = np.mean(np.stack(vectors), axis=0)
        mean = mean / max(float(np.linalg.norm(mean)), 1e-12)
        kind = "person" if case["class"] == "person" else "car"
        best = next(iter(case["best_per_camera"].values()), None)
        seed = {"id": f"refine{gid}", "global_id": int(gid), "kind": kind,
                "camera_id": best["camera"] if best else next(iter(index.cameras)),
                "time": max(0.0, (best["first"] or 0) - float(index.cameras.get(best["camera"], {}).get("offset") or 0))
                if best else 0.0, "frame_index": 0, "box": None, "embedding": mean.tolist(),
                "plate": (case["plates"] or [None])[0], "class_name": kind, "conf": 1.0}
        overrides = {"time_windows": windows, "decode_strategy": "frames",
                     "imgsz": int(request.get("imgsz", 960)),
                     "process_fps": float(request.get("process_fps", 10)),
                     "motion_gate": False}
        name = f"Focused re-analysis of #{gid} ({index.manifest.get('analysis_name') or run_id})"
        seconds = round(sum(b - a for a, b in windows), 1)
        # Same cameras as the analysis being refined (not whatever is loaded now).
        cameras = [{"id": v["camera_id"], "name": v.get("name", v["camera_id"]), "path": v["path"],
                    "start_offset_seconds": v.get("start_offset_seconds", 0.0),
                    "recording_start": v.get("recording_start"),
                    "recording_start_source": v.get("recording_start_source"),
                    "imgsz": v.get("detector_imgsz")}
                   for v in index.manifest.get("videos", []) if Path(v.get("path", "")).exists()]
        if not cameras:
            raise HTTPException(409, "The original videos of this analysis are no longer on this computer.")
        job = jobs.start_run(overrides=overrides, name=name[:100], targets_override=[seed],
                             cameras_override=cameras)
        job["refine_windows_seconds"] = seconds
        return job
