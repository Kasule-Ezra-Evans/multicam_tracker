"""Tests for the sampler, log schemas, registry loading and CLI help."""
import csv
import subprocess
import sys
import time
from pathlib import Path

import pytest

from multicam.sampler import SystemSampler
from multicam.runlog import RunLogger, FRAME_FIELDS, TRACK_FIELDS, IDENTITY_FIELDS
from multicam.registry import load_registry, models_of_type

ROOT = Path(__file__).resolve().parents[1]


def test_sampler_collects_rows():
    sampler = SystemSampler(interval=0.2)
    sampler.start()
    time.sleep(0.7)
    rows = sampler.stop()
    assert len(rows) >= 2
    assert all("cpu_percent" in r and "ram_mb" in r for r in rows)


def test_log_schemas(tmp_path):
    logger = RunLogger(tmp_path)
    logger.log_frame({key: 0 for key in FRAME_FIELDS} | {"camera": "c", "processed": True})
    logger.log_track({key: 0 for key in TRACK_FIELDS} | {"camera": "c"})
    logger.log_identity({key: "" for key in IDENTITY_FIELDS} | {"track_key": "c:1", "global_id": 1})
    logger.close()
    for name, fields in [("frames.csv", FRAME_FIELDS), ("tracks.csv", TRACK_FIELDS),
                         ("identities.csv", IDENTITY_FIELDS)]:
        with open(tmp_path / name, newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            assert reader.fieldnames == fields
            assert len(list(reader)) == 1


def test_summary_written(tmp_path):
    logger = RunLogger(tmp_path)
    logger.log_frame({"camera": "c", "processed": True, "warmup": False, "timestamp": 0.0})
    logger.close()
    summary = logger.write_summary({"mode": "benchmark", "videos": []}, [])
    assert (tmp_path / "summary.json").exists()
    assert "latency_ms" in summary and "stage_ms" in summary


def test_registry_loads():
    registry = load_registry()
    assert models_of_type(registry, "detector")
    assert models_of_type(registry, "reid", "person")
    assert models_of_type(registry, "tracker")
    assert not models_of_type(registry, "ocr")            # people only: no plates
    assert not models_of_type(registry, "reid", "vehicle")


@pytest.mark.parametrize("script", ["run.py", "manage_models.py", "app.py"])
def test_cli_help(script):
    result = subprocess.run([sys.executable, str(ROOT / script), "--help"],
                            capture_output=True, text=True, cwd=ROOT)
    assert result.returncode == 0
    assert "usage" in result.stdout.lower()