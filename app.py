#!/usr/bin/env python3
"""Local web app entry point.

Start it like a FastAPI app:
    python app.py
then open http://127.0.0.1:8000 in a browser.

Everything runs locally and offline. Use --host / --port to change the address.
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))


def main():
    """Create the app and run it with uvicorn."""
    parser = argparse.ArgumentParser(description="Multi-camera tracker web app.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true", help="auto-reload on code changes (dev)")
    args = parser.parse_args()

    import uvicorn
    from multicam.server.api import create_app

    app = create_app()
    print(f"\nMulti-Camera Tracker running at http://{args.host}:{args.port}\n")
    uvicorn.run(app, host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()