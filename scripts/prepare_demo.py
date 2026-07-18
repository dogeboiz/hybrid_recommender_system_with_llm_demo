"""
Train a demo-ready MF+Sem checkpoint with catalog for the Streamlit UI.
Usage:
  python scripts/prepare_demo.py --epochs 40
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=4096)
    args = parser.parse_args()

    cmd = [
        sys.executable,
        str(ROOT / "train" / "train_hybrid.py"),
        "--dataset",
        "movies",
        "--models",
        "mf+sem",
        "--epochs",
        str(args.epochs),
        "--batch_size",
        str(args.batch_size),
    ]
    print("Running:", " ".join(cmd))
    code = subprocess.call(cmd, cwd=str(ROOT))
    if code != 0:
        raise SystemExit(code)
    ckpt = ROOT / "models" / "checkpoints" / "movies_mf_sem.pt"
    print(f"\nDemo checkpoint ready: {ckpt}")
    print("Launch UI:")
    print("  streamlit run app/streamlit_app.py")


if __name__ == "__main__":
    main()
