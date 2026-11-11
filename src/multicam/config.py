"""Configuration loading and merging.

Settings come from three places, later ones winning:
1. config/default.yaml
2. a user YAML file (``--config`` or the web UI's last_selection.yaml)
3. explicit overrides (command-line flags or the web UI run form)
"""

from pathlib import Path
import copy

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "default.yaml"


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


def load_config(user_path=None, overrides=None):
    """Return the effective config: defaults + user file + overrides."""
    config = load_yaml(DEFAULT_CONFIG_PATH)
    if user_path:
        config = deep_merge(config, load_yaml(user_path))
    # None overrides mean "not set" and are ignored.
    clean = {k: v for k, v in (overrides or {}).items() if v is not None}
    config = deep_merge(config, clean)
    # Local hardware only: CPU, or the Intel integrated GPU/NPU through
    # OpenVINO. Never CUDA or a discrete GPU; unknown values become "auto".
    from .accel import normalize_device
    config["device"] = normalize_device(config.get("device", "auto"))
    return config
