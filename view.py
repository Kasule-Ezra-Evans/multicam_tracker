#!/usr/bin/env python3
"""Open the replay viewer.

The replay viewer lives in the local web app (it reads logs only and runs no
models). This launcher starts the app if needed and opens a browser; pick the
run in the Replay tab. Equivalent to: python app.py  then open the Replay tab.

Usage:
  python view.py            # start app + open browser
  python view.py --run NAME # start app + open browser, then load NAME in Replay
"""

import argparse
import sys
import threading
import time
import webbrowser
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))


def main():
    """Start the web app and open the replay viewer in a browser."""
    parser = argparse.ArgumentParser(description="Open the replay viewer (web app).")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--run", default=None, help="run name to load in the Replay tab")
    args = parser.parse_args()

    import uvicorn
    from multicam.server.api import create_app
    app = create_app()
    url = f"http://{args.host}:{args.port}/"
    thread = threading.Thread(target=lambda: uvicorn.run(app, host=args.host, port=args.port),
                              daemon=True)
    thread.start()
    time.sleep(1.5)
    webbrowser.open(url)
    print(f"Replay viewer: {url}  (open the Replay tab"
          + (f" and load '{args.run}'" if args.run else "") + ")")
    print("Press Ctrl+C to stop.")
    try:
        while thread.is_alive():
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()