"""
Startup scripts for convenience.
"""
import sys
import subprocess
from pathlib import Path

ROOT = Path(__file__).parent


def start_backend():
    subprocess.run([
        sys.executable, "-m", "uvicorn",
        "backend.main:app",
        "--reload",
        "--reload-dir", "backend",
        "--host", "0.0.0.0",
        "--port", "8000",
    ], cwd=ROOT)


def start_frontend():
    subprocess.run([
        sys.executable, "-m", "streamlit",
        "run", "frontend/app.py",
        "--server.port", "8501",
        "--server.headless", "true",
    ], cwd=ROOT)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("service", choices=["backend", "frontend"])
    args = parser.parse_args()
    if args.service == "backend":
        start_backend()
    else:
        start_frontend()
