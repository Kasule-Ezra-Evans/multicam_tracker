"""Model registry: one YAML file describing every selectable model.

Each entry records where the weights came from, what they were trained on,
and an honest status:
  ready               - trained weights present and loadable
  needs_training      - only ImageNet (or no Re-ID) weights exist
  bootstrap_synthetic - trained on generated data, never for accuracy claims
  weights_missing     - nothing could be obtained
  not_installed       - optional dependency is not installed
"""

import hashlib
from pathlib import Path

from .config import PROJECT_ROOT, load_yaml, save_yaml

REGISTRY_PATH = PROJECT_ROOT / "models" / "registry.yaml"
MODELS_DIR = PROJECT_ROOT / "models"

STATUSES = ["ready", "needs_training", "bootstrap_synthetic", "weights_missing", "not_installed"]


def load_registry(path=None):
    """Load the registry dict. Returns {'models': {name: entry}}."""
    path = Path(path) if path else REGISTRY_PATH
    if not path.exists():
        return {"models": {}}
    return load_yaml(path) or {"models": {}}


def save_registry(registry, path=None):
    """Save the registry back to disk."""
    save_yaml(Path(path) if path else REGISTRY_PATH, registry)


def get_model(registry, name, model_type=None, domain=None):
    """Find one model by name, optionally filtering by type and domain."""
    for entry in registry.get("models", {}).values():
        if entry["name"] != name:
            continue
        if model_type and entry.get("type") != model_type:
            continue
        if domain and entry.get("domain", "person") != domain:
            continue
        return entry
    return None


def models_of_type(registry, model_type, domain=None):
    """Return all entries of a type (and Re-ID domain), sorted by name."""
    out = []
    for entry in registry.get("models", {}).values():
        if entry.get("type") != model_type:
            continue
        if domain and entry.get("domain", "person") != domain:
            continue
        out.append(entry)
    return sorted(out, key=lambda e: e["name"])


def weights_path(entry):
    """Absolute path of a model's weight file (weights are stored relative)."""
    rel = entry.get("weights")
    if not rel:
        return None
    path = Path(rel)
    return path if path.is_absolute() else PROJECT_ROOT / path


_SHA_CACHE = {}


def sha256_of(path):
    """SHA-256 of a file, or None when the file does not exist.

    Cached by (path, size, mtime): statuses are refreshed often and hashing a
    200 MB detector every time made option/model listing slow.
    """
    path = Path(path)
    if not path.exists():
        return None
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    if key in _SHA_CACHE:
        return _SHA_CACHE[key]
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    _SHA_CACHE[key] = digest.hexdigest()
    return _SHA_CACHE[key]


def count_onnx_params(path):
    """Count scalar parameters in an ONNX model from its initializers."""
    try:
        import onnx
        model = onnx.load(str(path))
        total = 0
        for initializer in model.graph.initializer:
            size = 1
            for dim in initializer.dims:
                size *= int(dim)
            total += size
        return total
    except Exception:
        return None


def refresh_status(entry):
    """Update an entry's status from what is actually on disk.

    Weightless backends (builtin trackers, histogram baseline, RapidOCR) need
    no file and keep their status. 'needs_training' is preserved (it describes
    the weights, not their presence). Only 'ready'/'bootstrap_synthetic' are
    downgraded to 'weights_missing' when their file is gone.
    """
    backend = entry.get("backend")
    if entry.get("status") == "not_installed" and backend != "openvino_ir":
        return entry["status"]
    if backend in ("builtin", "histogram", "rapidocr_onnx", "ensemble"):
        return entry["status"]  # no weight file of its own (an ensemble's members have theirs)
    path = weights_path(entry)
    if entry.get("backend") == "openvino_ir":
        try:
            import openvino  # noqa: F401
        except Exception:
            entry["status"] = "not_installed"
            return entry["status"]
        if entry.get("status") == "not_installed":
            entry["status"] = "weights_missing"
        if path is not None and not Path(path).with_suffix(".bin").exists():
            path = None
    if path is not None and Path(path).exists():
        if entry.get("status") == "weights_missing":
            entry["status"] = entry.get("download_status", "ready")
        entry["sha256"] = sha256_of(path)
        entry["size_mb"] = round(Path(path).stat().st_size / 1e6, 2)
    else:
        if entry.get("status") in ("ready", "bootstrap_synthetic"):
            entry["status"] = "weights_missing"
    return entry["status"]