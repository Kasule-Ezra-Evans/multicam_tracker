#!/usr/bin/env python3
"""Model management CLI: list, download, add and verify registry models.

Examples:
  python manage_models.py list
  python manage_models.py download --all
  python manage_models.py download --model osnet_x0_25
  python manage_models.py add --type detector --name my_yolo --weights best.onnx
  python manage_models.py add --type reid --domain vehicle --name my_reid --arch osnet_x0_5 --weights m.onnx --trained-on veri776
  python manage_models.py verify
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from multicam import model_manager  # noqa: E402


def command_list(args):
    """Print every model grouped by type and domain with its status."""
    models = model_manager.list_models()
    groups = {}
    for entry in models:
        key = entry["type"] + (f" ({entry.get('domain', 'person')})" if entry["type"] == "reid" else "")
        groups.setdefault(key, []).append(entry)
    for group, entries in groups.items():
        print(f"\n== {group} ==")
        for entry in sorted(entries, key=lambda e: e["name"]):
            source = entry.get("trained_on") or entry.get("url") or ""
            print(f"  {entry['name']:<24} {entry['status']:<20} {source}")


def command_download(args):
    """Download weights for one model or all models that have a source URL."""
    results = model_manager.download_models(name=args.model, domain=args.domain,
                                            all_models=args.all, force=args.force)
    if args.model and not results:
        print(f"No model named '{args.model}'. Run: python manage_models.py list")
        return
    for result in results:
        print(f"[{result['status']}] {result['name']}: {result['detail']}")


def command_add(args):
    """Register a weight file the user supplies."""
    try:
        entry = model_manager.add_model(
            args.type, args.name, args.weights, arch=args.arch, domain=args.domain,
            trained_on=args.trained_on, engine=args.engine, backend=args.backend,
            licence=args.licence)
        print(f"[ok] added {entry['name']} ({entry['type']}, status={entry['status']})")
    except FileNotFoundError as error:
        print(error)


def command_verify(args):
    """Verify every ready model and print OK or FAIL with parameter counts."""
    results = model_manager.verify_models()
    ok_count = fail_count = 0
    for result in results:
        if result["ok"] is None:
            print(f"[{result['status']:<18}] {result['name']}")
            continue
        params = result.get("params")
        params_text = f" params={params:,}" if isinstance(params, int) else ""
        print(f"[{'OK' if result['ok'] else 'FAIL':<18}] {result['name']:<24} {result['detail']}{params_text}")
        ok_count += result["ok"]
        fail_count += not result["ok"]
    print(f"\nVerified: {ok_count} OK, {fail_count} FAIL")


def main():
    """Parse arguments and dispatch to a command."""
    parser = argparse.ArgumentParser(description="Manage multicam_tracker models.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="list all models and statuses")

    download = sub.add_parser("download", help="download weights")
    download.add_argument("--model")
    download.add_argument("--domain", default=None)
    download.add_argument("--all", action="store_true")
    download.add_argument("--force", action="store_true")

    add = sub.add_parser("add", help="register a user-supplied weight file")
    add.add_argument("--type", required=True,
                     choices=["detector", "tracker", "reid", "plate_detector", "ocr"])
    add.add_argument("--name", required=True)
    add.add_argument("--weights", required=True)
    add.add_argument("--arch")
    add.add_argument("--domain", default="person", choices=["person", "vehicle"])
    add.add_argument("--trained-on", dest="trained_on")
    add.add_argument("--engine")
    add.add_argument("--backend")
    add.add_argument("--licence")

    sub.add_parser("verify", help="load each ready model and run a dummy inference")
    args = parser.parse_args()
    {"list": command_list, "download": command_download,
     "add": command_add, "verify": command_verify}[args.command](args)


if __name__ == "__main__":
    main()