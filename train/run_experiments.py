"""
Convenience wrapper: run MovieLens experiments with GPU defaults.
Forwards CLI flags to train_hybrid.py.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description="Run hybrid recommender experiments")
    parser.add_argument("--dataset", choices=["movies", "books", "both"], default="movies")
    parser.add_argument(
        "--backbone",
        choices=["mf", "lightgcn", "all"],
        default="all",
        help="Which CF backbone family to train",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--eval_users", type=int, default=None)
    parser.add_argument(
        "--skip_baseline",
        action="store_true",
        help="Skip non-semantic CF baselines (mf / lightgcn without +sem)",
    )
    parser.add_argument("--use_rag", action="store_true", default=True)
    parser.add_argument("--no_rag", action="store_true", help="Disable RAG")
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--device", default=None)
    args, extra = parser.parse_known_args()

    models = []
    if args.backbone in ("mf", "all"):
        if not args.skip_baseline:
            models.append("mf")
        models.append("mf+sem")
    if args.backbone in ("lightgcn", "all"):
        if not args.skip_baseline:
            models.append("lightgcn")
        models.append("lightgcn+sem")
    if args.backbone == "all" and not args.skip_baseline:
        models.append("semantic_only")

    cmd = [
        sys.executable,
        str(ROOT / "train" / "train_hybrid.py"),
        "--dataset",
        args.dataset,
        "--models",
        *models,
    ]
    if args.use_rag and not args.no_rag:
        cmd.append("--use_rag")
    if args.epochs is not None:
        cmd.extend(["--epochs", str(args.epochs)])
    if args.eval_users is not None:
        cmd.extend(["--eval_users", str(args.eval_users)])
    if args.lr is not None:
        cmd.extend(["--lr", str(args.lr)])
    if args.batch_size is not None:
        cmd.extend(["--batch_size", str(args.batch_size)])
    if args.device is not None:
        cmd.extend(["--device", args.device])
    cmd.extend(extra)

    print("Running:", " ".join(cmd))
    raise SystemExit(subprocess.call(cmd, cwd=str(ROOT)))


if __name__ == "__main__":
    main()
