"""Investigation API: live run view, target check, people, cases, search, reviews,
clip export and the case report. Everything reads the per-run index
(runindex.py) or small live files, never whole logs."""

import base64
import csv
import html
import io
import json
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import Body, HTTPException
from fastapi.responses import FileResponse, HTMLResponse

from ..export import clock_text, export_person_clip, file_sha256, cached_sha256
from ..runindex import get_index

# Exports and hashing run one at a time in the background, so they never
# compete with each other (analyses have their own compute lane).
_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="evidence")
_TASKS = {}
_LOCK = threading.Lock()


def _task(kind, fn, **meta):
    task_id = uuid.uuid4().hex[:10]
    state = {"id": task_id, "kind": kind, "status": "queued", "progress": 0.0, "result": None,
             "error": None, "created": time.time(), **meta}
    with _LOCK:
        _TASKS[task_id] = state

    def progress(value):
        state["progress"] = round(float(value), 3)

    def run():
        state["status"] = "running"
        try:
            state["result"] = fn(progress)
            state["status"] = "done"
            state["progress"] = 1.0
        except Exception as error:
            state["status"] = "error"
            state["error"] = str(error)

    _EXECUTOR.submit(run)
    return state


def register(app, runs_dir, jobs):
    """Add the investigation routes to the FastAPI app."""

    def run_dir_of(run_id):
        path = (runs_dir / run_id).resolve()
        if runs_dir.resolve() not in path.parents or not path.exists():
            raise HTTPException(404, "Unknown run")
        return path

    def index_of(run_id):
        try:
            return get_index(run_dir_of(run_id))
        except FileNotFoundError as error:
            raise HTTPException(409, str(error))

    # ---------------- live run view ----------------
    @app.get("/api/runs/{run_id}/live")
    def live(run_id: str, since: int = 0):
        """Progress, newest identified people, target sightings. ``since`` = rows already seen."""
        run_dir = run_dir_of(run_id)
        progress = {}
        if (run_dir / "progress.json").exists():
            try:
                progress = json.loads((run_dir / "progress.json").read_text(encoding="utf-8"))
            except (ValueError, OSError):
                progress = {}
        job = jobs.get(run_id) or {}
        rows = []
        path = run_dir / "identities.csv"
        if path.exists():
            with open(path, newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                for number, row in enumerate(reader):
                    if number >= since:
                        rows.append(row)
        total = since + len(rows)
        targets = []
        targets_path = run_dir / "targets" / "targets.json"
        if targets_path.exists():
            targets = [{k: v for k, v in t.items() if k != "embedding"}
                       for t in json.loads(targets_path.read_text(encoding="utf-8"))]
        target_ids = {str(t["global_id"]) for t in targets}
        manifest_path = run_dir / "manifest.json"
        cameras = {}
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            cameras = {v["camera_id"]: {"name": v.get("name"), "offset": v.get("start_offset_seconds", 0.0),
                                        "recording_start": v.get("recording_start")}
                       for v in manifest.get("videos", [])}
        def compact(row):
            return {"track_key": row["track_key"], "global_id": row["global_id"], "class": row["class"],
                    "camera": row["track_key"].split(":")[0], "first": float(row["first_time"]),
                    "last": float(row["last_time"]), "matched_by": row["matched_by"],
                    "upper_color": row.get("upper_color", ""), "lower_color": row.get("lower_color", ""),
                    "thumb": f"/api/runs/{run_id}/thumb/{row['track_key']}"}
        sightings = [compact(r) for r in rows if r["global_id"] in target_ids]
        pictures = {}
        if (run_dir / "live").exists():
            for picture in (run_dir / "live").glob("*.jpg"):
                pictures[picture.stem] = int(picture.stat().st_mtime_ns // 1_000_000)
        return {"status": job.get("status"), "progress": job.get("progress"), "name": job.get("name"),
                "live": progress or job.get("live"), "since": total, "identified": total,
                "target_sightings": sightings, "targets": targets, "cameras": cameras,
                "pictures": pictures}

    @app.get("/api/runs/{run_id}/live-boxes")
    def live_boxes(run_id: str, offset: int = 0):
        """New boxes of the selected people since ``offset`` (bytes), plus how far
        each camera has been analysed (global seconds) so finished chapters can play."""
        run_dir = run_dir_of(run_id)
        rows, new_offset = [], offset
        path = run_dir / "live_boxes.csv"
        if path.exists():
            with open(path, "rb") as handle:
                handle.seek(max(0, offset))
                data = handle.read()
            complete = data[:data.rfind(b"\n") + 1] if b"\n" in data else b""
            new_offset = offset + len(complete)
            for line in complete.decode("utf-8").splitlines():
                parts = line.split(",")
                if len(parts) == 7:
                    rows.append([parts[1], float(parts[2]), *[float(v) for v in parts[3:]]] + [int(parts[0])])
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8")) \
            if (run_dir / "manifest.json").exists() else {}
        cameras = {v["camera_id"]: {"name": v.get("name"), "offset": v.get("start_offset_seconds", 0.0),
                                    "recording_start": v.get("recording_start"), "width": v.get("width"),
                                    "height": v.get("height"), "fps": v.get("fps")}
                   for v in manifest.get("videos", [])}
        progress = {}
        if (run_dir / "progress.json").exists():
            try:
                progress = json.loads((run_dir / "progress.json").read_text(encoding="utf-8"))
            except (ValueError, OSError):
                progress = {}
        job = jobs.get(run_id) or {}
        finished = job.get("status") in ("done", "cancelled", "error") or (run_dir / "summary.json").exists()
        marks = {cam: (1e9 if finished else float(t) + float(cameras.get(cam, {}).get("offset") or 0))
                 for cam, t in (progress.get("watermark_seconds") or {}).items()}
        if finished:
            marks = {cam: 1e9 for cam in cameras}
        return {"rows": rows, "offset": new_offset, "watermarks": marks, "cameras": cameras,
                "status": job.get("status"), "finished": finished}

    @app.get("/api/runs/{run_id}/live-frame/{name}")
    def live_frame(run_id: str, name: str):
        """A live picture: '<camera>' (selection visible) or '<camera>_overview'."""
        path = run_dir_of(run_id) / "live" / f"{Path(name).name}.jpg"
        if not path.exists():
            raise HTTPException(404, "No picture yet")
        return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    # ---------------- targets ----------------
    @app.get("/api/runs/{run_id}/targets")
    def run_targets(run_id: str):
        index = index_of(run_id)
        out = []
        for target in index.targets():
            case = index.case(target["global_id"]) if target["found"] else None
            target["best_per_camera"] = case["best_per_camera"] if case else {}
            target["cameras_seen"] = sorted(target["best_per_camera"])
            out.append(target)
        return {"targets": out, "cameras": index.cameras, "review_mode": index.review_mode}

    @app.get("/api/runs/{run_id}/target-image/{target_id}/{kind}")
    def target_image(run_id: str, target_id: str, kind: str):
        if kind not in ("frame", "crop"):
            raise HTTPException(404, "Unknown image")
        path = run_dir_of(run_id) / "targets" / f"{Path(target_id).name}_{kind}.jpg"
        if not path.exists():
            raise HTTPException(404, "No image")
        return FileResponse(path, media_type="image/jpeg")

    # ---------------- people, cases, search, reviews ----------------
    @app.get("/api/runs/{run_id}/people")
    def people(run_id: str, cls: str = "", camera: str = "", start: float = None, end: float = None,
               min_cameras: int = 1, uncertain: bool = False, upper: str = "", lower: str = "",
               plate: str = "", seeded: bool = False, sort: str = "first", limit: int = 60, offset: int = 0):
        index = index_of(run_id)
        result = index.people(cls=cls or None, camera=camera or None, start=start, end=end,
                              min_cameras=max(1, min_cameras), uncertain=uncertain, upper=upper or None,
                              lower=lower or None, plate=plate or None, seeded=seeded, sort=sort,
                              limit=max(1, min(200, limit)), offset=max(0, offset))
        result["cameras"] = index.cameras
        result["review_mode"] = index.review_mode
        return result

    @app.get("/api/runs/{run_id}/case/{gid}")
    def case(run_id: str, gid: int):
        index = index_of(run_id)
        result = index.case(gid)
        if result is None:
            raise HTTPException(404, "Nobody with that ID")
        result["companions"] = index.companions(gid)
        result["exports"] = _exports_for(run_dir_of(run_id), gid)
        return result

    @app.get("/api/runs/{run_id}/case/{gid}/boxes")
    def case_boxes(run_id: str, gid: int):
        """All boxes of one person (camera, t, x1, y1, x2, y2) for the follow player."""
        return [r[:6] for r in index_of(run_id).boxes(gid)]

    @app.get("/api/runs/{run_id}/similar")
    def similar(run_id: str, track_key: str = "", target: str = "", limit: int = 40, exclude_gid: int = None):
        index = index_of(run_id)
        if target:
            is_person, vector = index.target_vector(target)
        else:
            is_person, vector = index.vector_for(track_key)
        if vector is None:
            raise HTTPException(404, "No appearance data for that picture")
        return index.similar(vector, is_person, limit=max(1, min(200, limit)), exclude_gid=exclude_gid)

    @app.post("/api/runs/{run_id}/review")
    def review(run_id: str, request: dict = Body(...)):
        index = index_of(run_id)
        try:
            return {"review": index.set_review(request.get("track_key"), request.get("verdict"),
                                               request.get("global_id"))}
        except (ValueError, TypeError) as error:
            raise HTTPException(400, str(error))

    # ---------------- evidence: clip export, hashes, report ----------------
    @app.post("/api/runs/{run_id}/export/{gid}")
    def start_export(run_id: str, gid: int):
        index = index_of(run_id)
        run_dir = run_dir_of(run_id)
        name = index.manifest.get("analysis_name") or run_id
        out = run_dir / "exports" / f"person_{gid}_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
        return _task("export", lambda progress: export_person_clip(index, gid, out, analysis_name=name,
                                                                   progress=progress),
                     run_id=run_id, global_id=gid)

    @app.post("/api/runs/{run_id}/hash-videos")
    def hash_videos(run_id: str):
        index = index_of(run_id)
        paths = [c["path"] for c in index.cameras.values() if c.get("path") and Path(c["path"]).exists()]

        def work(progress):
            result = {}
            for number, path in enumerate(paths):
                result[path] = file_sha256(path, lambda f: progress((number + f) / max(1, len(paths))))
            return result
        return _task("hash", work, run_id=run_id)

    @app.get("/api/evidence-tasks/{task_id}")
    def task_status(task_id: str):
        with _LOCK:
            state = _TASKS.get(task_id)
        if not state:
            raise HTTPException(404, "Unknown task")
        return state

    @app.get("/api/runs/{run_id}/exports/{name}")
    def export_file(run_id: str, name: str):
        path = run_dir_of(run_id) / "exports" / Path(name).name
        if not path.exists() or path.suffix != ".mp4":
            raise HTTPException(404, "No such export")
        return FileResponse(path, media_type="video/mp4", filename=path.name)

    @app.get("/api/runs/{run_id}/case/{gid}/report", response_class=HTMLResponse)
    def report(run_id: str, gid: int):
        index = index_of(run_id)
        result = index.case(gid)
        if result is None:
            raise HTTPException(404, "Nobody with that ID")
        result["companions"] = index.companions(gid)
        return HTMLResponse(_report_html(index, run_dir_of(run_id), result))


def _exports_for(run_dir, gid):
    folder = run_dir / "exports"
    if not folder.exists():
        return []
    out = []
    for meta in sorted(folder.glob(f"person_{gid}_*.json")):
        try:
            info = json.loads(meta.read_text(encoding="utf-8"))
            info["url"] = f"/api/runs/{run_dir.name}/exports/{info['file']}"
            out.append(info)
        except (ValueError, KeyError):
            continue
    return out


def _img_data(path, max_height=160):
    import cv2
    image = cv2.imread(str(path))
    if image is None:
        return ""
    if image.shape[0] > max_height:
        scale = max_height / image.shape[0]
        image = cv2.resize(image, (max(1, int(image.shape[1] * scale)), max_height))
    ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return "data:image/jpeg;base64," + base64.b64encode(buffer.tobytes()).decode() if ok else ""


def _report_html(index, run_dir, case):
    """Self-contained HTML case report (print to PDF from the browser)."""
    esc = html.escape
    cams = index.cameras
    gid = case["global_id"]
    label = "Person" if case["class"] == "person" else "Vehicle"
    name = index.manifest.get("analysis_name") or run_dir.name

    def cam_name(cid):
        return cams.get(cid, {}).get("name", cid)

    def when(cid, t):
        return clock_text(cams.get(cid, {}), t, True)

    target = next((t for t in index.targets() if t["global_id"] == gid), None)
    parts = [f"""<!doctype html><html><head><meta charset="utf-8"><title>{label} #{gid} - case report</title>
<style>body{{font:14px/1.45 system-ui,Segoe UI,Arial;margin:32px;color:#222}}h1{{margin:0 0 4px}}h2{{margin-top:28px;border-bottom:1px solid #ddd}}
table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #ddd;padding:4px 6px;text-align:left;font-size:13px}}
.muted{{color:#666}}.imgs img{{height:120px;margin:4px;border:1px solid #ccc}}.warn{{color:#a15c00}}.bad{{text-decoration:line-through;color:#999}}
@media print{{body{{margin:12mm}}}}</style></head><body>
<h1>{label} #{gid} — case report</h1>
<p class="muted">Analysis “{esc(name)}” · run {esc(run_dir.name)} · report created {time.strftime('%Y-%m-%d %H:%M:%S')}<br>
Identities come from whole-body appearance matching (no face recognition). Boxes and matches are machine output and must be checked by a person.</p>"""]
    if target:
        frame = _img_data(run_dir / "targets" / f"{target['id']}_frame.jpg", 300)
        crop = _img_data(run_dir / "targets" / f"{target['id']}_crop.jpg", 300)
        parts.append(f"<h2>Who was selected</h2><p>Clicked in {esc(cam_name(target['camera_id']))} at "
                     f"{esc(when(target['camera_id'], float(target['time'] or 0) + float(cams.get(target['camera_id'], {}).get('offset') or 0)))}.</p>"
                     f"<div class='imgs'><img src='{frame}'><img src='{crop}'></div>")
    parts.append("<h2>Best picture per camera</h2><div class='imgs'>")
    for cid, track in sorted(case["best_per_camera"].items()):
        image = _img_data(run_dir / "thumbs" / f"{track['track_key'].replace(':', '_')}.jpg")
        parts.append(f"<figure style='display:inline-block;margin:4px'><img src='{image}'><figcaption class='muted'>"
                     f"{esc(cam_name(cid))}<br>{esc(when(cid, track['first'] or 0))}</figcaption></figure>")
    parts.append("</div>")
    if case["segments"]:
        start, end = case["first"], case["last"]
        span = max(1.0, end - start)
        lanes = sorted({s["camera"] for s in case["segments"]})
        width, lane_h = 900, 26
        svg = [f"<svg width='{width + 140}' height='{lane_h * len(lanes) + 30}' xmlns='http://www.w3.org/2000/svg' "
               f"font-family='system-ui' font-size='12'>"]
        for row, cid in enumerate(lanes):
            y = row * lane_h + 4
            svg.append(f"<text x='0' y='{y + 15}'>{esc(cam_name(cid))}</text>"
                       f"<rect x='130' y='{y}' width='{width}' height='{lane_h - 6}' fill='#f3f3f3'/>")
            for s in case["segments"]:
                if s["camera"] == cid:
                    x = 130 + (s["start"] - start) / span * width
                    w = max(2.0, (s["end"] - s["start"]) / span * width)
                    svg.append(f"<rect x='{x:.1f}' y='{y}' width='{w:.1f}' height='{lane_h - 6}' fill='#e08a1e'/>")
        y = lane_h * len(lanes) + 22
        svg.append(f"<text x='130' y='{y}'>{esc(when(lanes[0], start))}</text>"
                   f"<text x='{130 + width}' y='{y}' text-anchor='end'>{esc(when(lanes[0], end))}</text></svg>")
        parts.append("<h2>Presence timeline</h2>" + "".join(svg))
    parts.append("<h2>Route and time in each camera</h2><table><tr><th>#</th><th>Camera</th><th>From</th><th>To</th>"
                 "<th>Seconds</th></tr>")
    for number, step in enumerate(case["route"], 1):
        parts.append(f"<tr><td>{number}</td><td>{esc(cam_name(step['camera']))}</td><td>{esc(when(step['camera'], step['start']))}</td>"
                     f"<td>{esc(when(step['camera'], step['end']))}</td><td>{step['end'] - step['start']:.1f}</td></tr>")
    parts.append("</table>")
    parts.append("<h2>Every sighting and how it was matched</h2><table><tr><th>Camera</th><th>From</th><th>To</th>"
                 "<th>Matched by</th><th>Confidence</th><th>Colours</th><th>Review</th></tr>")
    for track in case["tracks"]:
        css = " class='bad'" if track["review"] == "rejected" else ""
        flag = " <span class='warn'>(uncertain)</span>" if track["uncertain"] else ""
        conf = f"{track['confidence']:.2f}" if track["confidence"] is not None else "–"
        parts.append(f"<tr{css}><td>{esc(cam_name(track['camera']))}</td><td>{esc(when(track['camera'], track['first'] or 0))}</td>"
                     f"<td>{esc(when(track['camera'], track['last'] or 0))}</td><td>{esc(track['matched_by'] or '')}{flag}</td>"
                     f"<td>{conf}</td><td>{esc(track['upper_color'] or '')} / {esc(track['lower_color'] or '')}</td>"
                     f"<td>{esc(track['review'] or 'not reviewed')}</td></tr>")
    parts.append("</table>")
    if case.get("companions"):
        parts.append("<h2>Seen together with</h2><p>" + ", ".join(
            f"#{c['global_id']} ({c['seconds_together']:.0f} s)" for c in case["companions"]) + "</p>")
    exports = _exports_for(run_dir, gid)
    parts.append("<h2>Evidence integrity</h2><table><tr><th>File</th><th>SHA-256</th></tr>")
    for cid, cam in sorted(cams.items()):
        digest = cached_sha256(cam.get("path") or "") if cam.get("path") else None
        parts.append(f"<tr><td>Source video {esc(cam_name(cid))}: {esc(str(cam.get('path')))}</td>"
                     f"<td>{esc(digest or 'not computed yet (use “Compute video hashes”)')}</td></tr>")
    for item in exports:
        parts.append(f"<tr><td>Exported clip {esc(item['file'])} ({item['footage_seconds']} s, {esc(item['encoder'])})</td>"
                     f"<td>{esc(item['sha256'])}</td></tr>")
    config = index.manifest.get("config") or {}
    execution = index.manifest.get("execution") or {}
    parts.append("</table><h2>How the analysis was done</h2><p class='muted'>" + esc(
        f"Detector {config.get('detector')}, person Re-ID {config.get('reid')}, {config.get('process_fps')} frames/s "
        f"requested, picture size {config.get('imgsz')}, match threshold {config.get('match_threshold')}, "
        f"devices {execution.get('placement')}, toolkit {index.manifest.get('toolkit_version')}.") + "</p></body></html>")
    return "".join(parts)
