"""Automatic model placement: put every model on the device that runs it best.

An ordinary laptop may have up to three compute devices:
  CPU  - always present. Best at branching work (tracking, matching, logging,
         colour conversion) and the fallback for every model.
  GPU  - Intel integrated GPU (OpenVINO). Present on almost every Intel laptop.
  NPU  - Intel AI Boost (Core Ultra and newer). MANY laptops do not have one,
         so it is used only when OpenVINO reports it AND a test compile of the
         actual model succeeds on it.

For each model the planner measures inference time on each usable device
(once per machine/model/shape; results are cached in models/.ov_cache), then
chooses the assignment that keeps the busiest device least busy, given how
often each model is called. Typical result on an Intel Core Ultra laptop:
detector -> iGPU, Re-ID and plate detector -> NPU, everything else -> CPU.
"""

import itertools
import json
import threading
import time
from pathlib import Path

import numpy as np

from .accel import openvino_core, openvino_devices

CACHE_PATH = Path(__file__).resolve().parents[2] / "models" / ".ov_cache" / "placement.json"
_LOCK = threading.Lock()

# The CPU also runs decoding/tracking/matching; a model there costs extra.
CPU_PENALTY = 1.5


def accelerators():
    """Usable OpenVINO accelerator names on this machine, e.g. ['GPU', 'NPU']."""
    devices = openvino_devices()
    found = []
    gpu = next((d for d in devices if d.startswith("GPU")), None)
    if gpu:
        found.append(gpu)
    if "NPU" in devices:  # only when the machine really has one
        found.append("NPU")
    return found


def _load_cache():
    try:
        return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_cache(cache):
    try:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        CACHE_PATH.write_text(json.dumps(cache, indent=1), encoding="utf-8")
    except Exception:
        pass


def _cache_key(path, shape, device):
    path = Path(path)
    stamp = int(path.stat().st_mtime) if path.exists() else 0
    try:
        import openvino
        version = openvino.__version__
    except Exception:
        version = "none"
    return f"{path.name}|{stamp}|{'x'.join(str(s) for s in shape)}|{device}|{version}"


def measure(path, shape, device, repeats=5):
    """Milliseconds per call of a model on one device, or None if it fails there.

    device: "CPU" (ONNX Runtime for .onnx, OpenVINO CPU for .xml), "GPU", "NPU".
    """
    path = Path(path)
    tensor = np.random.rand(*shape).astype(np.float32)
    try:
        if device == "CPU" and path.suffix.lower() == ".onnx":
            from .inference import ModelRunner
            runner = ModelRunner(path, device="cpu", threads=2, flexible_batch=True)
            run = lambda: runner.run(tensor)  # noqa: E731
        else:
            core = openvino_core()
            if core is None:
                return None
            model = core.read_model(str(path))
            model.reshape({model.inputs[0].any_name: list(shape)})
            config = {"PERFORMANCE_HINT": "LATENCY"}
            if device == "CPU":
                config["INFERENCE_NUM_THREADS"] = 2
            compiled = core.compile_model(model, device, config)
            request = compiled.create_infer_request()
            run = lambda: request.infer({0: tensor})  # noqa: E731
        run()
        run()
        start = time.perf_counter()
        for _ in range(repeats):
            run()
        return (time.perf_counter() - start) / repeats * 1000.0
    except Exception:
        return None


def timings_for(path, shape, devices, progress=None):
    """{device: ms or None} for one model, using the per-machine cache."""
    with _LOCK:
        cache = _load_cache()
        out = {}
        dirty = False
        for device in devices:
            key = _cache_key(path, shape, device)
            if key not in cache:
                if progress:
                    progress(f"Testing {Path(path).stem} on {device} (first time only)")
                cache[key] = measure(path, shape, device)
                dirty = True
            out[device] = cache[key]
        if dirty:
            _save_cache(cache)
        return out


def plan(models, allow_accelerators=True, progress=None):
    """Assign each model to a device.

    models: {role: {"path": Path, "shape": [...], "calls_per_second": float}}
    Returns {"devices": {role: "GPU"|"NPU"|"CPU"}, "timings_ms": {...},
             "busy": {device: fraction of a second busy per second}}.
    """
    devices = (accelerators() if allow_accelerators else []) + ["CPU"]
    timings = {role: timings_for(spec["path"], spec["shape"], devices, progress)
               for role, spec in models.items()}
    roles = list(models)
    best = None
    for combo in itertools.product(devices, repeat=len(roles)):
        busy = {d: 0.0 for d in devices}
        valid = True
        for role, device in zip(roles, combo):
            ms = timings[role].get(device)
            if ms is None:
                valid = False
                break
            cost = ms * (CPU_PENALTY if device == "CPU" else 1.0)
            busy[device] += cost * models[role]["calls_per_second"] / 1000.0
        if not valid:
            continue
        score = (max(busy.values()), sum(busy.values()))
        if best is None or score < best[0]:
            best = (score, dict(zip(roles, combo)), busy)
    if best is None:
        return {"devices": {role: "CPU" for role in roles}, "timings_ms": timings, "busy": {}}
    return {"devices": best[1], "timings_ms": timings,
            "busy": {d: round(v, 3) for d, v in best[2].items()}}
