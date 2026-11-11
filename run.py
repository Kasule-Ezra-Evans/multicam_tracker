#!/usr/bin/env python3
"""Run the tracking pipeline from the command line.

Examples:
  python run.py --self-test
  python run.py --interactive
  python run.py --cameras config/cameras.yaml --detector yolo11n --tracker ocsort \
      --reid osnet_x0_25 --car-linking plate_then_appearance --mode benchmark

The web app (python app.py) is the recommended interface; this CLI mirrors it.
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from multicam.config import load_config, load_yaml, save_yaml, PROJECT_ROOT as ROOT  # noqa: E402
from multicam.registry import (load_registry, models_of_type, refresh_status,  # noqa: E402
                               get_model)
from multicam.video import probe_video  # noqa: E402


def cameras_from_file(path):
    """Load cameras from a YAML file and probe each video."""
    data = load_yaml(path)
    cameras = []
    for camera in data.get("cameras", []):
        video_path = Path(camera["path"])
        if not video_path.is_absolute():
            video_path = ROOT / video_path
        camera = dict(camera)
        camera["path"] = str(video_path)
        camera["info"] = probe_video(video_path)
        cameras.append(camera)
    return cameras


def interactive_menu(config):
    """Text menu built from the registry; saves config/last_selection.yaml."""
    registry = load_registry()
    for entry in registry["models"].values():
        refresh_status(entry)

    def choose(label, kind, current, domain=None):
        entries = models_of_type(registry, kind, domain)
        print(f"\n{label} (current: {current})")
        for index, entry in enumerate(entries):
            print(f"  {index}: {entry['name']:<24} [{entry['status']}] {entry.get('trained_on', '')}")
        raw = input("  pick number (Enter keeps current): ").strip()
        if raw.isdigit() and 0 <= int(raw) < len(entries):
            return entries[int(raw)]["name"]
        return current

    config["detector"] = choose("Detector", "detector", config.get("detector"))
    config["tracker"] = choose("Tracker", "tracker", config.get("tracker"))
    config["reid"] = choose("Person Re-ID", "reid", config.get("reid"), "person")
    config["vehicle_reid"] = choose("Vehicle Re-ID", "reid", config.get("vehicle_reid"), "vehicle")
    config["plate_detector"] = choose("Plate detector", "plate_detector", config.get("plate_detector"))
    config["ocr"] = choose("OCR", "ocr", config.get("ocr"))
    for key, options in [
        ("car_linking", ["plate", "appearance", "plate_then_appearance"]),
        ("crop_selection", ["first", "all", "sharpness", "sharpness_size", "sharpness_size_straightness"]),
        ("mode", ["benchmark", "inspection"]),
    ]:
        print(f"\n{key}: {options} (current: {config.get(key)})")
        raw = input("  pick value (Enter keeps current): ").strip()
        if raw in options:
            config[key] = raw
    for key in ("process_fps", "imgsz"):
        raw = input(f"\n{key} (current {config.get(key)}): ").strip()
        if raw:
            config[key] = float(raw) if key == "process_fps" else int(raw)
    save_yaml(ROOT / "config" / "last_selection.yaml", config)
    print("\nSaved config/last_selection.yaml")
    return config


def build_arg_parser():
    """Define every command-line option."""
    parser = argparse.ArgumentParser(description="Multi-camera tracking pipeline.")
    parser.add_argument("--config", help="YAML config overriding defaults")
    parser.add_argument("--cameras", default=str(ROOT / "config" / "cameras.yaml"))
    parser.add_argument("--run-dir")
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--detector")
    parser.add_argument("--tracker")
    parser.add_argument("--reid")
    parser.add_argument("--vehicle-reid", dest="vehicle_reid")
    parser.add_argument("--car-linking", dest="car_linking")
    parser.add_argument("--plate-detector", dest="plate_detector")
    parser.add_argument("--ocr")
    parser.add_argument("--mode", choices=["benchmark", "inspection"])
    parser.add_argument("--process-fps", dest="process_fps", type=float)
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--camera-workers", dest="camera_workers", type=int,
                        help="Detector calls in flight (0 = automatic)")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--device", choices=["auto", "cpu", "gpu", "npu"],
                        help="Where models run: auto (Intel iGPU if present), cpu, gpu (iGPU), npu")
    parser.add_argument("--hw-decode", dest="hw_decode", choices=["auto", "off"],
                        help="Hardware video decoding on the iGPU (auto) or software (off)")
    parser.add_argument("--no-motion-gate", dest="motion_gate", action="store_const", const=False,
                        help="Run the detector on every sampled frame, even on empty static scenes")
    parser.add_argument("--write-video", action="store_true")
    return parser


def main():
    """Parse arguments and run the requested mode."""
    args = build_arg_parser().parse_args()
    if args.self_test:
        from multicam.selftest import run_self_test
        result = run_self_test()
        raise SystemExit(0 if result["all_passed"] else 1)

    overrides = {key: getattr(args, key) for key in
                 ("detector", "tracker", "reid", "vehicle_reid", "car_linking",
                  "plate_detector", "ocr", "mode", "process_fps", "imgsz",
                  "camera_workers", "threads", "device", "hw_decode", "motion_gate")}
    config = load_config(args.config, overrides)
    if args.interactive:
        config = interactive_menu(config)

    cameras = cameras_from_file(args.cameras)
    if not cameras:
        print("No cameras found. Add videos in config/cameras.yaml or use the web app (python app.py).")
        raise SystemExit(1)

    from multicam.pipeline import Pipeline
    pipeline = Pipeline(config, cameras, run_dir=args.run_dir)
    summary = pipeline.run()
    print(f"\nRun complete: {pipeline.run_dir}")
    print(f"  frames processed: {summary['frames_processed']}")
    print(f"  global IDs: {summary['global_ids']}")
    print(f"  throughput: {summary['throughput_fps']} fps")
    print(f"  real-time factor: {summary['real_time_factor']}")
    print(f"  timeline speed: {summary.get('timeline_speed')}x real time")
    print(f"  detector device: {summary.get('detector_device')}")
    print(f"  summary: {pipeline.run_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
