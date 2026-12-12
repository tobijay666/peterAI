"""Start Peter's web console and open it in the browser.

    python run_peter.py                # http://localhost:8000 (this computer only)
    python run_peter.py --port 9000
    python run_peter.py --lan          # also reachable from other devices on this network

Runs with the project's virtual environment (.venv, made by setup_peter.py), whichever
Python starts this script. Stop with Ctrl+C.
"""
from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_PY = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0]
    except Exception:
        return "<this computer's IP address>"


def _open_when_ready(url: str, port: int) -> None:
    for _ in range(240):                       # first start loads models: allow up to 2 minutes
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                webbrowser.open(url)
                return
        except OSError:
            time.sleep(0.5)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--lan", action="store_true", help="listen on the local network too (0.0.0.0)")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    if not VENV_PY.exists():
        print("Peter is not set up yet. Run:  python setup_peter.py")
        return 1
    if not (ROOT / ".env").exists():
        print("No .env found. Run:  python setup_peter.py   (it creates one)")
        return 1
    if not (ROOT / "web" / "dist" / "index.html").exists():
        print("Warning: the web console is not built (web/dist is missing) - only the API will run.\n"
              "Install Node.js 18+ and run:  python setup_peter.py")

    host = "0.0.0.0" if args.lan else "127.0.0.1"
    url = f"http://localhost:{args.port}"
    print(f"\nStarting Peter on {url}  (Ctrl+C to stop)")
    if args.lan:
        print(f"Other devices on this network: http://{_lan_ip()}:{args.port}\n"
              "  (the microphone only works on localhost or HTTPS)")
    print("The first start takes a little longer while the embedding model loads.\n")
    if not args.no_browser:
        threading.Thread(target=_open_when_ready, args=(url, args.port), daemon=True).start()
    try:
        return subprocess.call([str(VENV_PY), "-m", "uvicorn", "server.app:app",
                                "--host", host, "--port", str(args.port)], cwd=str(ROOT))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
