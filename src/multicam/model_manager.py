"""Model management logic shared by the CLI (manage_models.py) and the web API."""

import shutil
import urllib.request
from pathlib import Path

import numpy as np

from .config import PROJECT_ROOT
from .registry import (load_registry, save_registry, get_model, weights_path,
                       refresh_status, count_onnx_params, MODELS_DIR)


def list_models():
    """Refresh statuses and return all models grouped for display."""
    registry = load_registry()
    for entry in registry["models"].values():
        refresh_status(entry)
    save_registry(registry)
    return list(registry["models"].values())


def _download_file(url, destination):
    """Download a URL to a local path."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "multicam-tracker"})
    with urllib.request.urlopen(request, timeout=300) as response:
        head = response.read(512)
        # Some model hosts answer a missing file with an HTML page and HTTP 200.
        if head.lstrip()[:15].lower().startswith((b"<!doctype html", b"<html")):
            raise ValueError(f"{url} returned a web page, not a model file")
        with open(destination, "wb") as out:
            out.write(head)
            shutil.copyfileobj(response, out)


def download_models(name=None, domain=None, all_models=False, force=False):
    """Download weights; return a list of per-model results."""
    registry = load_registry()
    if name:
        entry = get_model(registry, name, domain=domain)
        entries = [entry] if entry else []
    else:
        entries = list(registry["models"].values())
    results = []
    for entry in entries:
        url = entry.get("download_url")
        path = weights_path(entry)
        if not url:
            if name:
                results.append({"name": entry["name"], "status": "skip",
                                "detail": entry.get("notes", "no automatic source")})
            continue
        if path and path.exists() and not force:
            results.append({"name": entry["name"], "status": "have", "detail": str(path)})
            continue
        if not path:
            path = MODELS_DIR / entry["type"] / f"{entry['name']}{Path(url).suffix or '.onnx'}"
            entry["weights"] = str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")
        try:
            _download_file(url, path)
            if url.lower().endswith(".xml"):
                # OpenVINO IR: the weights live in a .bin next to the .xml.
                _download_file(url[:-4] + ".bin", path.with_suffix(".bin"))
            entry["status"] = entry.get("download_status", "ready")
            refresh_status(entry)
            results.append({"name": entry["name"], "status": "ok", "detail": str(path)})
        except Exception as error:
            results.append({"name": entry["name"], "status": "fail", "detail": str(error)})
    save_registry(registry)
    return results


def add_model(model_type, name, weights, arch=None, domain="person", trained_on=None,
              engine=None, backend=None, licence=None):
    """Register a user-supplied weight file; returns the new entry."""
    registry = load_registry()
    source = Path(weights)
    if not source.exists():
        raise FileNotFoundError(f"Weights file not found: {source}")
    folder = MODELS_DIR / model_type
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / f"{name}{source.suffix}"
    shutil.copyfile(source, destination)
    trained_on = trained_on or "unknown"
    status = "ready"
    if model_type == "reid" and trained_on.lower() in ("imagenet", "imagenet only", "unknown"):
        status = "needs_training"
    entry = {
        "name": name, "type": model_type, "architecture": arch or name,
        "backend": backend or "onnx",
        "weights": str(destination.relative_to(PROJECT_ROOT)),
        "trained_on": trained_on, "licence": licence or "user-supplied",
        "status": status, "params": None, "notes": f"Added by user from {source.name}.",
    }
    if model_type == "reid":
        entry["domain"] = domain
    if model_type == "ocr":
        entry["engine"] = engine or "crnn"
    registry["models"][name] = entry
    refresh_status(entry)
    save_registry(registry)
    return entry


def _verify_entry(entry):
    """Load one ready model and run a dummy inference; return (ok, detail)."""
    from .detectors import YoloOnnxDetector
    from .reid import OsnetOnnxReID, HistogramReID
    from .plate_detector import PlateDetector
    from .ocr import RapidOcrEngine, SegCnnEngine
    from .trackers import build_tracker

    kind = entry["type"]
    backend = entry.get("backend")
    image = (np.random.rand(200, 320, 3) * 255).astype("uint8")
    try:
        if kind in ("detector", "plate_detector"):
            path = weights_path(entry)
            if kind == "detector":
                YoloOnnxDetector(path, classes=[0, 2]).detect(image)
            else:
                PlateDetector(path).detect_plates(image)
            return True, "inference ok"
        if kind == "reid":
            if backend == "histogram":
                HistogramReID().embed([image])
            else:
                OsnetOnnxReID(weights_path(entry)).embed([image])
            return True, "embedding ok"
        if kind == "ocr":
            engine = entry.get("engine")
            if engine == "paddleocr":
                RapidOcrEngine().read(image)
            elif engine == "seg_cnn":
                SegCnnEngine().read(image)
            else:
                return False, f"engine '{engine}' needs trained weights (see notes)"
            return True, "ocr loads ok"
        if kind == "tracker":
            build_tracker(entry["name"], {"track_buffer_seconds": 2.0, "process_fps": 10})
            return True, "tracker ok"
        return False, f"unknown type {kind}"
    except Exception as error:
        return False, str(error)[:160]


def verify_models():
    """Verify every model, fill params/sha256/size; return per-model results."""
    registry = load_registry()
    results = []
    for entry in registry["models"].values():
        refresh_status(entry)
        path = weights_path(entry)
        if path and path.exists() and entry.get("backend") == "onnx":
            entry["params"] = count_onnx_params(path)
        if entry["status"] != "ready":
            results.append({"name": entry["name"], "status": entry["status"],
                            "ok": None, "detail": "not ready", "params": entry.get("params")})
            continue
        ok, detail = _verify_entry(entry)
        results.append({"name": entry["name"], "status": entry["status"], "ok": ok,
                        "detail": detail, "params": entry.get("params")})
    save_registry(registry)
    return results