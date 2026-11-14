"""FastAPI application: the browser app's backend.

Run with ``python app.py`` (starts uvicorn) and open http://127.0.0.1:8000.
Everything runs locally; nothing is uploaded anywhere.
"""

import gzip
import io
import json
from pathlib import Path
from typing import Optional

import cv2
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Body, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..config import PROJECT_ROOT, WORK_ROOT
from ..registry import load_registry, models_of_type, refresh_status, get_model
from ..video import frame_at
from .. import model_manager
from .state import Workspace, THUMB_DIR
from .jobs import JobManager, RUNS_DIR
from .replay import load_replay, video_path_for_camera

WEB_DIR = PROJECT_ROOT / "web" / "static"


def _downscale(frame, width):
    """Shrink a frame to a maximum width for fast preview streaming."""
    if not width or frame.shape[1] <= width:
        return frame
    scale = width / frame.shape[1]
    return cv2.resize(frame, (width, int(frame.shape[0] * scale)), interpolation=cv2.INTER_AREA)


class TargetRequest(BaseModel):
    camera_id: str
    time: float
    x: float = 0.0
    y: float = 0.0
    kind: str = "person"  # person | car
    box: Optional[list] = None  # hand-drawn [x1, y1, x2, y2] when detection cannot find them


class OffsetRequest(BaseModel):
    offset: float = 0.0


class RunRequest(BaseModel):
    name: Optional[str] = None
    config: Optional[dict] = None


class DownloadRequest(BaseModel):
    name: Optional[str] = None
    all: bool = False


def create_app(workspace=None):
    """Build the FastAPI app, wiring routes to the workspace and job manager."""
    workspace = workspace or Workspace()
    jobs = JobManager(workspace)
    app = FastAPI(title="Multi-Camera Tracker", version="1.0.0")
    app.state.workspace = workspace
    app.state.jobs = jobs

    # ---------------- workspace & cameras ----------------
    @app.get("/api/workspace")
    def get_workspace():
        return {
            "cameras": workspace.cameras,
            "targets": [workspace.public_target(t) for t in workspace.targets],
            "config": workspace.effective_config(),
        }

    @app.post("/api/cameras")
    async def upload_camera(file: UploadFile = File(...), name: Optional[str] = Form(None)):
        # Stream to disk in chunks so large videos never sit fully in RAM.
        import tempfile
        suffix = Path(file.filename or "video.mp4").suffix
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp:
            temp_path = temp.name
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                temp.write(chunk)
        try:
            camera = workspace.add_camera_file(temp_path, file.filename or "video.mp4", name)
        except Exception as error:
            Path(temp_path).unlink(missing_ok=True)
            raise HTTPException(400, f"Could not read video: {error}")
        return camera

    @app.post("/api/cameras/local")
    def add_local_camera(request: dict = Body(...)):
        """Register a video already on this computer by full path (no upload)."""
        try:
            return workspace.add_camera_local(request.get("path", ""), request.get("name"))
        except ValueError as error:
            raise HTTPException(400, str(error))
        except Exception as error:
            raise HTTPException(400, f"Could not read video: {error}")

    @app.delete("/api/cameras/{camera_id}")
    def delete_camera(camera_id: str):
        if not workspace.delete_camera(camera_id):
            raise HTTPException(404, "Unknown camera")
        return {"ok": True}

    @app.put("/api/cameras/{camera_id}/offset")
    def set_offset(camera_id: str, request: OffsetRequest):
        camera = workspace.set_offset(camera_id, request.offset)
        if not camera:
            raise HTTPException(404, "Unknown camera")
        return camera

    @app.put("/api/cameras/{camera_id}/start")
    def set_recording_start(camera_id: str, request: dict = Body(...)):
        """Wall-clock time of the camera's first frame (ISO), or empty to reset."""
        try:
            camera = workspace.set_recording_start(camera_id, request.get("recording_start"))
        except ValueError:
            raise HTTPException(400, "Use a date and time like 2026-11-10T21:30:00")
        if not camera:
            raise HTTPException(404, "Unknown camera")
        return camera

    @app.put("/api/cameras/{camera_id}/imgsz")
    def set_camera_imgsz(camera_id: str, request: dict = Body(...)):
        """Detector picture size for this camera only (empty = global setting)."""
        camera = workspace.set_camera_imgsz(camera_id, request.get("imgsz"))
        if not camera:
            raise HTTPException(404, "Unknown camera")
        return camera

    @app.get("/api/cameras/{camera_id}/video")
    def camera_video(camera_id: str):
        camera = workspace.get_camera(camera_id)
        if not camera:
            raise HTTPException(404, "Unknown camera")
        return FileResponse(camera["path"], media_type="video/mp4")

    @app.get("/api/cameras/{camera_id}/frame")
    def camera_frame(camera_id: str, t: float = 0.0, w: int = 0):
        camera = workspace.get_camera(camera_id)
        if not camera:
            raise HTTPException(404, "Unknown camera")
        frame, _, _ = frame_at(camera["path"], t)
        if frame is None:
            raise HTTPException(400, "Could not read frame")
        frame = _downscale(frame, w)
        ok, buffer = cv2.imencode(".jpg", frame)
        return Response(content=buffer.tobytes(), media_type="image/jpeg")

    @app.get("/api/cameras/{camera_id}/detect")
    def camera_detect(camera_id: str, t: float = 0.0):
        """Detections on one frame, so the UI can highlight what a click would select."""
        camera = workspace.get_camera(camera_id)
        if not camera:
            raise HTTPException(404, "Unknown camera")
        try:
            _, _, _, detections = workspace.frame_and_detections(camera, t)
        except ValueError as error:
            raise HTTPException(400, str(error))
        return [{"box": [round(v, 1) for v in d["box"]], "cls": d["cls"],
                 "class_name": d["class_name"], "conf": round(d["conf"], 3)}
                for d in detections]

    @app.get("/api/cameras/{camera_id}/thumb")
    def camera_thumb(camera_id: str):
        camera = workspace.get_camera(camera_id)
        if not camera:
            raise HTTPException(404, "Unknown camera")
        frame, _, _ = frame_at(camera["path"], 0.0)
        if frame is None:
            raise HTTPException(400, "Could not read frame")
        height, width = frame.shape[:2]
        scale = 320 / width
        frame = cv2.resize(frame, (320, int(height * scale)))
        ok, buffer = cv2.imencode(".jpg", frame)
        return Response(content=buffer.tobytes(), media_type="image/jpeg")

    # ---------------- targets (click-to-track) ----------------
    @app.post("/api/targets")
    def create_target(request: TargetRequest):
        if request.kind != "person":
            raise HTTPException(400, "Only people can be selected (car tracking was removed).")
        try:
            target = workspace.select_target(request.camera_id, request.time,
                                             request.x, request.y, request.kind, box=request.box)
        except ValueError as error:
            raise HTTPException(400, str(error))
        except FileNotFoundError as error:
            raise HTTPException(400, f"Model weights missing: {error}")
        return workspace.public_target(target)

    @app.get("/api/targets")
    def list_targets():
        return [workspace.public_target(t) for t in workspace.targets]

    @app.delete("/api/targets/{target_id}")
    def delete_target(target_id: str):
        if not workspace.delete_target(target_id):
            raise HTTPException(404, "Unknown target")
        return {"ok": True}

    @app.get("/api/targets/{target_id}/thumb")
    def target_thumb(target_id: str):
        path = THUMB_DIR / f"{target_id}.jpg"
        if not path.exists():
            raise HTTPException(404, "Unknown target")
        return FileResponse(path, media_type="image/jpeg")

    # ---------------- config & options ----------------
    @app.get("/api/config")
    def get_config():
        return workspace.effective_config()

    @app.put("/api/config")
    def put_config(partial: dict = Body(...)):
        return workspace.save_config(partial)

    @app.get("/api/options")
    def get_options():
        registry = load_registry()
        for entry in registry["models"].values():
            refresh_status(entry)
        def pack(kind, domain=None):
            return [{"name": e["name"], "status": e["status"],
                     "trained_on": e.get("trained_on"), "notes": e.get("notes", "")}
                    for e in models_of_type(registry, kind, domain)]
        # Settings has no model menus any more (the app uses the measured best
        # models, see /api/models-in-use); these lists serve the Compare page,
        # where models are compared on purpose.
        return {
            "detector": pack("detector"), "tracker": pack("tracker"), "reid": pack("reid", "person"),
            "crop_selection": ["first", "all", "sharpness", "sharpness_size", "sharpness_size_straightness"],
            "mode": ["benchmark", "inspection"],
        }

    @app.get("/api/models-in-use")
    def models_in_use():
        """Which models the analysis uses and why (shown read-only in Settings)."""
        from ..pipeline import resolve_reid_name, resolve_model_name
        registry = load_registry()
        for entry in registry["models"].values():
            refresh_status(entry)
        config = workspace.effective_config()
        detector = resolve_model_name(registry, config.get("detector"), "detector")
        reid = resolve_reid_name(registry, config.get("reid", "auto"), "person")
        reid_entry = get_model(registry, reid, "reid", "person") if reid else None
        return {
            "detector": {"name": detector, "imgsz": config.get("imgsz"),
                         "why": "Finds the most recognisable people on your footage at a speed this laptop "
                                "sustains (measured against a much larger reference model)."},
            "reid": {"name": reid, "trained_on": (reid_entry or {}).get("trained_on"),
                     "thresholds": (reid_entry or {}).get("thresholds"),
                     "why": "Best at telling different people apart on your footage; its decision "
                            "thresholds were calibrated on your own cameras."},
            "tracker": resolve_model_name(registry, config.get("tracker"), "tracker"),
        }

    # ---------------- models ----------------
    @app.get("/api/models")
    def get_models():
        return model_manager.list_models()

    @app.post("/api/models/download")
    def download_models(request: DownloadRequest):
        return model_manager.download_models(name=request.name, all_models=request.all)

    @app.post("/api/models/add")
    async def add_model(file: UploadFile = File(...), type: str = Form(...), name: str = Form(...),
                        arch: Optional[str] = Form(None), domain: str = Form("person"),
                        trained_on: Optional[str] = Form(None), engine: Optional[str] = Form(None)):
        import tempfile
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(file.filename).suffix) as temp:
            temp.write(await file.read())
            temp_path = temp.name
        try:
            entry = model_manager.add_model(type, name, temp_path, arch=arch, domain=domain,
                                            trained_on=trained_on, engine=engine)
        finally:
            Path(temp_path).unlink(missing_ok=True)
        return entry

    @app.post("/api/models/verify")
    def verify_models():
        return model_manager.verify_models()

    # ---------------- runs ----------------
    @app.post("/api/runs")
    def start_run(request: RunRequest):
        try:
            return jobs.start_run(overrides=request.config, name=request.name)
        except ValueError as error:
            raise HTTPException(400, str(error))

    @app.get("/api/runs")
    def list_runs():
        return jobs.list_runs()

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str):
        job = jobs.get(run_id)
        if not job:
            raise HTTPException(404, "Unknown run")
        return job

    @app.post("/api/runs/{run_id}/pause")
    def pause_run(run_id: str):
        return {"ok": jobs.pause(run_id, True)}

    @app.post("/api/runs/{run_id}/resume")
    def resume_run(run_id: str):
        return {"ok": jobs.pause(run_id, False)}

    @app.post("/api/runs/{run_id}/stop")
    def stop_run(run_id: str):
        return {"ok": jobs.stop(run_id)}

    @app.put("/api/runs/{run_id}/label")
    def rename_run(run_id: str, request: dict = Body(...)):
        try:
            result = jobs.rename(run_id, request.get("name"))
        except ValueError as error:
            raise HTTPException(400, str(error))
        if not result:
            raise HTTPException(404, "Unknown analysis")
        return result

    replay_cache = {}

    @app.get("/api/runs/{run_id}/replay")
    def get_replay(run_id: str, request: Request):
        """Replay payload, built once per run version and sent gzip-compressed.

        A long run has hundreds of thousands of track rows; re-parsing the CSVs
        and sending them uncompressed on every open was slow.
        """
        run_dir = RUNS_DIR / run_id
        if not run_dir.exists() or RUNS_DIR.resolve() not in run_dir.resolve().parents:
            raise HTTPException(404, "Unknown run")
        version = tuple((name, (run_dir / name).stat().st_mtime_ns)
                        for name in ("summary.json", "tracks.csv", "identities.csv", "manifest.json")
                        if (run_dir / name).exists())
        cached = replay_cache.get(run_id)
        if cached is None or cached[0] != version:
            body = json.dumps(load_replay(run_dir, run_id), separators=(",", ":")).encode("utf-8")
            cached = (version, body, gzip.compress(body, compresslevel=5))
            replay_cache.clear()  # keep only the most recent run in memory
            replay_cache[run_id] = cached
        if "gzip" in request.headers.get("accept-encoding", ""):
            return Response(content=cached[2], media_type="application/json",
                            headers={"Content-Encoding": "gzip", "Vary": "Accept-Encoding"})
        return Response(content=cached[1], media_type="application/json")

    @app.get("/api/hardware")
    def get_hardware():
        """What this computer offers: CPU core types, iGPU/NPU, chosen device."""
        from ..accel import hardware_summary, resolve_device
        config = workspace.effective_config()
        runtime, device = resolve_device(config.get("device", "auto"))
        return {**hardware_summary(), "requested_device": config.get("device"),
                "runtime": runtime, "device": device}

    @app.get("/api/runs/{run_id}/summary")
    def get_summary(run_id: str):
        path = RUNS_DIR / run_id / "summary.json"
        if not path.exists():
            raise HTTPException(404, "No summary yet")
        return json.loads(path.read_text(encoding="utf-8"))

    @app.get("/api/runs/{run_id}/video/{camera_id}")
    def run_video(run_id: str, camera_id: str):
        path = video_path_for_camera(RUNS_DIR / run_id, camera_id)
        if not path or not Path(path).exists():
            raise HTTPException(404, "Video not found for this run")
        return FileResponse(path, media_type="video/mp4")

    @app.get("/api/runs/{run_id}/frame/{camera_id}")
    def run_frame(run_id: str, camera_id: str, t: float = 0.0, w: int = 0):
        """Server-decoded JPEG frame; sequential reads + cache keep replay fast."""
        from .frames import get_jpeg
        path = video_path_for_camera(RUNS_DIR / run_id, camera_id)
        if not path or not Path(path).exists():
            raise HTTPException(404, "Video not found for this run")
        data = get_jpeg(path, t, w)
        if data is None:
            raise HTTPException(400, "Could not read frame")
        return Response(content=data, media_type="image/jpeg",
                        headers={"Cache-Control": "no-store"})

    @app.get("/api/runs/{run_id}/thumb/{track_key}")
    def run_thumb(run_id: str, track_key: str):
        """Representative crop of one tracked object, for the results tables."""
        base = (RUNS_DIR / run_id / "thumbs").resolve()
        name = track_key.replace(":", "_") + ".jpg"
        target = (base / name).resolve()
        if not str(target).startswith(str(base)) or not target.exists():
            raise HTTPException(404, "No thumbnail for this track")
        return FileResponse(target, media_type="image/jpeg")

    @app.get("/api/runs/{run_id}/file")
    def run_file(run_id: str, path: str):
        base = (RUNS_DIR / run_id).resolve()
        target = (base / path).resolve()
        if not str(target).startswith(str(base)) or not target.exists():
            raise HTTPException(404, "File not found")
        return FileResponse(target)

    # ---------------- compare & evaluate ----------------
    @app.get("/api/experiments")
    def list_experiments():
        folder = WORK_ROOT / "config" / "experiments"
        return sorted(p.stem for p in folder.glob("*.yaml")) if folder.exists() else []

    @app.post("/api/compare")
    def start_compare(request: dict = Body(...)):
        try:
            return jobs.start_comparison(request.get("experiment", ""))
        except ValueError as error:
            raise HTTPException(400, str(error))

    @app.post("/api/compare-models")
    def start_model_compare(request: dict = Body(...)):
        """Wizard: vary one component over the same uploaded footage."""
        try:
            return jobs.start_model_compare(request.get("vary_key", ""),
                                            request.get("options", []),
                                            request.get("base") or None,
                                            request.get("ground_truth") or None)
        except ValueError as error:
            raise HTTPException(400, str(error))

    @app.get("/api/comparisons")
    def list_comparisons():
        return jobs.list_comparisons()

    @app.get("/api/comparisons/{name}")
    def get_comparison(name: str):
        return jobs.get_comparison(name)

    # ---------------- ground truth (verify a reference run) ----------------
    @app.get("/api/ground-truth")
    def list_ground_truth():
        from ..groundtruth import list_sets
        return list_sets()

    @app.get("/api/runs/{run_id}/gt-candidates")
    def gt_candidates(run_id: str, start: float = 0.0, end: float = 120.0):
        from ..groundtruth import candidates
        run_dir = RUNS_DIR / run_id
        if not (run_dir / "tracks.csv").exists():
            raise HTTPException(404, "Unknown or unfinished run")
        rows = candidates(run_dir, start, end)
        for row in rows:
            row["thumb"] = f"/api/runs/{run_id}/thumb/{row['track_key']}"
        return rows

    @app.post("/api/ground-truth")
    def create_ground_truth(request: dict = Body(...)):
        from ..groundtruth import build
        run_dir = RUNS_DIR / str(request.get("run_id", ""))
        if not (run_dir / "tracks.csv").exists():
            raise HTTPException(404, "Unknown or unfinished run")
        try:
            return build(run_dir, request.get("name"), request.get("labels") or {},
                         float(request.get("start", 0.0)), float(request.get("end", 120.0)))
        except ValueError as error:
            raise HTTPException(400, str(error))

    @app.post("/api/evaluate")
    def evaluate_run(request: dict = Body(...)):
        import sys
        sys.path.insert(0, str(PROJECT_ROOT))
        import evaluate as evaluate_module
        from ..groundtruth import GT_ROOT, safe_name
        run_id = request.get("run_id")
        run_dir = RUNS_DIR / run_id
        if not run_dir.exists():
            raise HTTPException(404, "Unknown run")
        if request.get("ground_truth"):
            gt_dir = GT_ROOT / safe_name(request["ground_truth"])
        else:
            gt_dir = PROJECT_ROOT / "ground_truth"
        result = evaluate_module.evaluate(run_dir, gt_dir if (gt_dir / "objects.csv").exists() else None)
        (run_dir / "evaluation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result

    # ---------------- investigation & evidence ----------------
    from .investigate import register as register_investigation
    register_investigation(app, RUNS_DIR, jobs)
    from .experimental import register as register_experimental
    register_experimental(app, RUNS_DIR, jobs, workspace)
    from .labeling_api import register as register_labeling
    register_labeling(app, workspace)

    # ---------------- static frontend ----------------
    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

        @app.get("/")
        def index():
            return FileResponse(str(WEB_DIR / "index.html"))

    return app
