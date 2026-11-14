"""Evidence helpers: clock times, cached file hashes and the per-person clip export.

Clip export only touches the moments a person is visible (plus a short margin),
so a person seen for 3 minutes costs about 3 minutes of small-frame decoding
and encoding, never whole videos. Encoding uses the Intel iGPU encoder
(h264_qsv) when present, else x264 "veryfast", else OpenCV's MPEG-4 writer.
"""

import bisect
import hashlib
import json
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from .config import PROJECT_ROOT, WORK_ROOT
from .video import open_capture

HASH_CACHE = WORK_ROOT / "data" / "hash_cache.json"
_HASH_LOCK = threading.Lock()


# ------------------------------------------------------------------ time
def clock_text(camera, t_global, with_date=False):
    """Wall-clock text for a global timestamp in one camera, else clip time."""
    local = max(0.0, float(t_global) - float(camera.get("offset") or 0.0))
    start = camera.get("recording_start")
    if start:
        try:
            stamp = datetime.fromisoformat(start) + timedelta(seconds=local)
            return stamp.strftime("%Y-%m-%d %H:%M:%S" if with_date else "%H:%M:%S")
        except ValueError:
            pass
    minutes, seconds = divmod(local, 60)
    hours, minutes = divmod(int(minutes), 60)
    return f"clip {hours:d}:{minutes:02d}:{seconds:04.1f}" if hours else f"clip {minutes:d}:{seconds:04.1f}"


# ------------------------------------------------------------------ hashes
def file_sha256(path, progress=None):
    """SHA-256 of a (possibly multi-GB) file, cached on disk by path+size+mtime."""
    path = Path(path)
    stat = path.stat()
    key = f"{path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}"
    with _HASH_LOCK:
        cache = json.loads(HASH_CACHE.read_text(encoding="utf-8")) if HASH_CACHE.exists() else {}
        if key in cache:
            return cache[key]
    digest = hashlib.sha256()
    done = 0
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
            done += len(chunk)
            if progress:
                progress(done / max(1, stat.st_size))
    value = digest.hexdigest()
    with _HASH_LOCK:
        cache = json.loads(HASH_CACHE.read_text(encoding="utf-8")) if HASH_CACHE.exists() else {}
        cache[key] = value
        HASH_CACHE.parent.mkdir(parents=True, exist_ok=True)
        HASH_CACHE.write_text(json.dumps(cache, indent=1), encoding="utf-8")
    return value


def cached_sha256(path):
    """SHA-256 if already computed, else None (never blocks)."""
    path = Path(path)
    if not path.exists() or not HASH_CACHE.exists():
        return None
    stat = path.stat()
    key = f"{path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}"
    return json.loads(HASH_CACHE.read_text(encoding="utf-8")).get(key)


# ------------------------------------------------------------------ encoding
class _Encoder:
    """MP4 writer: iGPU (h264_qsv) -> x264 -> OpenCV MPEG-4, whichever works."""

    def __init__(self, path, width, height, fps):
        self.path, self.kind = str(path), None
        try:
            import av
            for codec, pix in (("h264_qsv", "nv12"), ("libx264", "yuv420p")):
                if codec not in av.codecs_available:
                    continue
                try:
                    container = av.open(self.path, "w")
                    stream = container.add_stream(codec, rate=int(fps))
                    stream.width, stream.height, stream.pix_fmt = width, height, pix
                    if codec == "libx264":
                        stream.options = {"preset": "veryfast", "crf": "23"}
                    test = av.VideoFrame.from_ndarray(np.zeros((height, width, 3), np.uint8), format="bgr24")
                    packets = stream.encode(test)
                    self.av, self.container, self.stream, self.kind = av, container, stream, codec
                    for packet in packets:
                        container.mux(packet)
                    return
                except Exception:
                    try:
                        container.close()
                    except Exception:
                        pass
        except ImportError:
            pass
        self.writer = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        self.kind = "opencv_mp4v"

    def write(self, image):
        if self.kind == "opencv_mp4v":
            self.writer.write(image)
            return
        for packet in self.stream.encode(self.av.VideoFrame.from_ndarray(image, format="bgr24")):
            self.container.mux(packet)

    def close(self):
        if self.kind == "opencv_mp4v":
            self.writer.release()
            return
        for packet in self.stream.encode():
            self.container.mux(packet)
        self.container.close()


class _CameraFrames:
    """Sequential frame access for one camera (seek only on jumps)."""

    def __init__(self, path, fps):
        self.capture, _ = open_capture(path, "auto")
        self.fps = float(fps or 25.0)
        self.position = 0
        self.last = None

    def at(self, local_seconds):
        index = max(0, int(round(local_seconds * self.fps)))
        if index < self.position or index > self.position + 90:
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            self.position = index
        while self.position < index:
            if not self.capture.grab():
                return self.last
            self.position += 1
        ok, frame = self.capture.read()
        if ok:
            self.position += 1
            self.last = frame
        return self.last

    def close(self):
        self.capture.release()


def _box_at(times, rows, t, max_gap=1.0):
    """Interpolated box at time t from sorted (t, box) samples, or None."""
    if not times:
        return None
    i = bisect.bisect_left(times, t)
    before = rows[i - 1] if i > 0 else None
    after = rows[i] if i < len(rows) else None
    if before and after and after[0] - before[0] <= max_gap and after[0] > before[0]:
        w = (t - before[0]) / (after[0] - before[0])
        return [b + (a - b) * w for b, a in zip(before[1], after[1])]
    nearest = min((r for r in (before, after) if r), key=lambda r: abs(r[0] - t))
    return nearest[1] if abs(nearest[0] - t) <= 0.5 else None


def _fit(image, width, height):
    """Letterbox an image into width x height."""
    scale = min(width / image.shape[1], height / image.shape[0])
    resized = cv2.resize(image, (max(1, int(image.shape[1] * scale)), max(1, int(image.shape[0] * scale))),
                         interpolation=cv2.INTER_AREA)
    canvas = np.zeros((height, width, 3), np.uint8)
    y, x = (height - resized.shape[0]) // 2, (width - resized.shape[1]) // 2
    canvas[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    return canvas, scale, x, y


def _caption(image, text, y, color=(255, 255, 255), scale=0.6, background=(0, 0, 0)):
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    cv2.rectangle(image, (0, y - h - 8), (w + 16, y + 6), background, -1)
    cv2.putText(image, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def export_person_clip(index, gid, out_path, fps=8, padding=2.0, width=1280, height=720,
                       analysis_name="", progress=None, cancel=None, layout="sequence"):
    """Write one MP4 that follows a person across cameras, with boxes and captions.

    layout "sequence" (default): always ONE camera, full screen. When several
    cameras see the person at the same moment (overlapping views), that moment
    is played once per camera, one after the other, captioned "same moment,
    view 2 of 3". Longer, but every view is large and easy to follow.
    layout "grid": overlapping cameras side by side (up to 4 small panes).

    Returns a dict with path, sha256, encoder, seconds of footage, frame count.
    """
    case = index.case(gid)
    if not case or not case["segments"]:
        raise ValueError("Nobody to export: this person has no confirmed sightings.")
    cameras = index.cameras
    label = "Person" if case["class"] == "person" else "Vehicle"
    uncertain_keys = {t["track_key"] for t in case["tracks"] if t["uncertain"] and t["review"] != "confirmed"}
    samples = {}
    for camera, t, x1, y1, x2, y2, key in index.boxes(gid):
        samples.setdefault(camera, []).append((t, (x1, y1, x2, y2), key))
    times = {cam: [s[0] for s in rows] for cam, rows in samples.items()}
    boxes = {cam: [(s[0], s[1]) for s in rows] for cam, rows in samples.items()}
    keys_at = {cam: [s[2] for s in rows] for cam, rows in samples.items()}

    # Scenes: merged time ranges (with margin) and which cameras show the person.
    padded = sorted((max(0.0, s["start"] - padding), s["end"] + padding, s["camera"]) for s in case["segments"])
    scenes = []
    for start, end, camera in padded:
        if scenes and start <= scenes[-1]["end"]:
            scenes[-1]["end"] = max(scenes[-1]["end"], end)
            scenes[-1]["parts"].append((start, end, camera))
        else:
            scenes.append({"start": start, "end": end, "parts": [(start, end, camera)]})
    # One shot per camera per scene (sequence layout): the same moment again
    # from the next camera, in the order the cameras first saw the person.
    shots = []
    for scene in scenes:
        per_camera = {}
        for start, end, camera in scene["parts"]:
            a, b = per_camera.get(camera, (start, end))
            per_camera[camera] = (min(a, start), max(b, end))
        ordered = sorted(per_camera.items(), key=lambda kv: (kv[1][0], kv[0]))
        for k, (camera, (start, end)) in enumerate(ordered, start=1):
            shots.append({"camera": camera, "start": start, "end": end, "view": k, "views": len(ordered)})
    if layout == "sequence":
        total_frames = sum(int((s["end"] - s["start"]) * fps) + 1 for s in shots)
    else:
        total_frames = sum(int((s["end"] - s["start"]) * fps) + 1 for s in scenes)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    encoder = _Encoder(out_path, width, height, fps)
    readers = {}
    written = 0
    route_text = " > ".join(cameras.get(r["camera"], {}).get("name", r["camera"]) for r in case["route"][:8])
    try:
        title = np.full((height, width, 3), 24, np.uint8)
        _caption(title, f"{label} #{gid}  -  {analysis_name}", 120, scale=1.1)
        _caption(title, f"Route: {route_text}", 200, scale=0.7)
        first_cam = cameras.get(case["route"][0]["camera"], {})
        _caption(title, f"First seen {clock_text(first_cam, case['first'], True)}", 250, scale=0.7)
        _caption(title, f"Exported {time.strftime('%Y-%m-%d %H:%M:%S')} - boxes drawn by the analysis, "
                        f"not part of the original footage", 300, scale=0.55, color=(180, 220, 255))
        for _ in range(int(fps * 2)):
            encoder.write(title)

        def draw_pane(camera, t, pane_w, pane_h):
            """One camera's frame at time t, fitted to the pane, with the person's box and captions."""
            meta = cameras.get(camera, {})
            if camera not in readers:
                readers[camera] = _CameraFrames(meta.get("path"), meta.get("fps"))
            frame = readers[camera].at(t - float(meta.get("offset") or 0.0))
            if frame is None:
                return None
            pane, scale, ox, oy = _fit(frame, pane_w, pane_h)
            box = _box_at(times.get(camera, []), boxes.get(camera, []), t)
            unsure = False
            if box is not None:
                i = min(bisect.bisect_left(times[camera], t), len(times[camera]) - 1)
                unsure = keys_at[camera][i] in uncertain_keys
                x1, y1, x2, y2 = [int(v * scale) for v in box]
                color = (120, 190, 230) if unsure else (106, 154, 211)
                cv2.rectangle(pane, (x1 + ox, y1 + oy), (x2 + ox, y2 + oy), color, 3)
                cv2.putText(pane, f"#{gid}", (x1 + ox, max(18, y1 + oy - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
            _caption(pane, f"{meta.get('name', camera)}  {clock_text(meta, t, True)}", 24)
            if unsure:
                _caption(pane, "uncertain match - check", pane_h - 12, color=(120, 190, 230))
            return pane

        for shot in shots if layout == "sequence" else []:
            t = shot["start"]
            while t <= shot["end"]:
                if cancel is not None and cancel.is_set():
                    raise RuntimeError("Export cancelled")
                canvas = draw_pane(shot["camera"], t, width, height)
                if canvas is None:
                    canvas = np.zeros((height, width, 3), np.uint8)
                if shot["views"] > 1:
                    _caption(canvas, f"same moment, view {shot['view']} of {shot['views']}", 52,
                             color=(180, 220, 255), scale=0.55)
                _caption(canvas, f"{label} #{gid}", height - 14, color=(106, 154, 211), scale=0.55)
                encoder.write(canvas)
                written += 1
                if progress and written % 10 == 0:
                    progress(min(0.99, written / max(1, total_frames)))
                t += 1.0 / fps
        for scene in scenes if layout != "sequence" else []:
            t = scene["start"]
            while t <= scene["end"]:
                if cancel is not None and cancel.is_set():
                    raise RuntimeError("Export cancelled")
                visible = sorted({cam for start, end, cam in scene["parts"] if start <= t <= end})[:4]
                canvas = np.zeros((height, width, 3), np.uint8)
                cols = 1 if len(visible) == 1 else 2
                rows_n = 1 if len(visible) <= 2 else 2
                pane_w, pane_h = width // cols, height // rows_n if len(visible) > 2 else (
                    height if len(visible) == 1 else height // 2)
                for slot, camera in enumerate(visible):
                    pane = draw_pane(camera, t, pane_w, pane_h)
                    if pane is None:
                        continue
                    x = (slot % cols) * pane_w
                    y = (slot // cols) * pane_h if len(visible) > 2 else (
                        0 if len(visible) == 1 else (height - pane_h) // 2)
                    canvas[y:y + pane_h, x:x + pane_w] = pane
                _caption(canvas, f"{label} #{gid}", height - 14, color=(106, 154, 211), scale=0.55)
                encoder.write(canvas)
                written += 1
                if progress and written % 10 == 0:
                    progress(min(0.99, written / max(1, total_frames)))
                t += 1.0 / fps
    finally:
        for reader in readers.values():
            reader.close()
        encoder.close()
    sha = file_sha256(out_path)
    info = {"path": str(out_path), "file": out_path.name, "sha256": sha, "encoder": encoder.kind,
            "global_id": int(gid), "frames": written, "fps": fps,
            "footage_seconds": round(sum(s["end"] - s["start"] for s in scenes), 1),
            "segments": len(case["segments"]), "layout": layout,
            "footage_shown_seconds": round(sum(s["end"] - s["start"] for s in (shots if layout == "sequence" else scenes)), 1),
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    out_path.with_suffix(".json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    if progress:
        progress(1.0)
    return info
