"""
Gate ablation on MovieLens-small:
  MF vs MF+Sem (learnable gate) vs MF+Sem ungated (fixed gate≈1)
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    py = sys.executable
    cmd = [
        py, "-u", str(ROOT / "train" / "train_hybrid.py"),
        "--dataset", "movies",
        "--data_dir", str(ROOT / "data" / "movielens"),
        "--tag", "ablation_gate",
        "--models", "mf", "mf+sem", "mf+sem_ungated",
        "--epochs", "80",
        "--batch_size", "4096",
        "--eval_users", "500",
    ]
    print("RUN:", " ".join(cmd))
    code = subprocess.call(cmd, cwd=str(ROOT))
    print("exit", code)
    src = ROOT / "output" / "results" / "experiment_ablation_gate.json"
    if not src.exists():
        # train_hybrid names file experiment_{tag}.json only if tag in path — check movies key
        for p in (ROOT / "output" / "results").glob("experiment_*.json"):
            if "ablation" in p.name or p.stat().st_mtime > 0:
                print("see", p)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
