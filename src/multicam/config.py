"""Configuration loading and merging.

Settings come from three places, later ones winning:
1. config/default.yaml
2. a user YAML file (``--config`` or the web UI's last_selection.yaml)
3. explicit overrides (command-line flags or the web UI run form)
"""

from pathlib import Path
import copy
import os

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "default.yaml"
# Where the app keeps its own files (workspace and uploaded videos in data/,
# analyses in runs/, the last settings in config/). MULTICAM_WORKDIR gives a
# second app instance a separate place, so it never touches the main one's
# videos, analyses or settings. Models, datasets and default.yaml stay shared
# (read only during an analysis).
WORK_ROOT = Path(os.environ.get("MULTICAM_WORKDIR") or PROJECT_ROOT).resolve()


def load_yaml(path):
    """Read a YAML file and return a dict (empty dict for an empty file)."""
    path = Path(path)
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def save_yaml(path, data):
    """Write a dict to a YAML file, creating parent folders as needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, sort_keys=False, allow_unicode=True)


def deep_merge(base, override):
    """Recursively merge ``override`` into a copy of ``base`` and return it."""
    result = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


# Settings the app now decides itself, by measurement (docs/ACCURACY_LOG.md).
# Older saved selections may still contain them; they are ignored so an old
# choice (e.g. the small detector or a guessed threshold) cannot silently undo
# the accuracy work. Command-line overrides can still set them for experiments.
MANAGED_KEYS = {"detector", "imgsz", "conf", "reid", "reid_input_size", "tracker", "match_threshold",
                "threshold_experiment", "camera_geometry", "identity_merge", "identity_merge_threshold",
                "possible_threshold", "switch_threshold", "margin_threshold", "min_track_frames", "min_track_seconds",
                "top_k_crops", "crop_refresh", "refresh_crops", "refresh_interval", "classes", "person_id_timing", "embeddings_per_id",
                # removed features (cars and plates)
                "vehicle_reid", "vehicle_reid_input_size", "vehicle_match_threshold", "plate_detector",
                "ocr", "car_linking", "plate_stage_enabled", "top_n_car_crops", "paddleocr_mode",
                "plate_votes", "plate_conf_threshold", "plate_max_edits"}


def without_managed(settings):
    """A saved selection minus the settings the app manages itself."""
    return {k: v for k, v in (settings or {}).items() if k not in MANAGED_KEYS}


def load_config(user_path=None, overrides=None, user_managed=True):
    """Return the effective config: defaults + user file + overrides.

    user_managed=False drops MANAGED_KEYS from the user file (the web app).
    """
    config = load_yaml(DEFAULT_CONFIG_PATH)
    if user_path:
        user = load_yaml(user_path)
        config = deep_merge(config, user if user_managed else without_managed(user))
    # None overrides mean "not set" and are ignored.
    clean = {k: v for k, v in (overrides or {}).items() if v is not None}
    config = deep_merge(config, clean)
    # Local hardware only: CPU, or the Intel integrated GPU/NPU through
    # OpenVINO. Never CUDA or a discrete GPU; unknown values become "auto".
    from .accel import normalize_device
    config["device"] = normalize_device(config.get("device", "auto"))
    return config
