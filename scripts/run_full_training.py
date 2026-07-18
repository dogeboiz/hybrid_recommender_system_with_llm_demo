"""
Full training suite for thesis datasets.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "output" / "results"
CKPT = ROOT / "models" / "checkpoints"


def run(cmd: list[str]) -> int:
    print("\n" + "=" * 70)
    print("RUN:", " ".join(cmd))
    print("=" * 70)
    return subprocess.call(cmd, cwd=str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=4096)
    parser.add_argument("--eval_users", type=int, default=400)
    parser.add_argument("--skip_1m", action="store_true")
    parser.add_argument("--skip_books", action="store_true")
    parser.add_argument("--skip_small", action="store_true")
    args = parser.parse_args()

    py = sys.executable
    train = str(ROOT / "train" / "train_hybrid.py")
    models = ["mf", "mf+sem", "lightgcn", "lightgcn+sem", "semantic_only"]
    RESULTS.mkdir(parents=True, exist_ok=True)
    CKPT.mkdir(parents=True, exist_ok=True)
    summary = {"runs": []}

    if not args.skip_small:
        code = run(
            [
                py, train,
                "--dataset", "movies",
                "--data_dir", str(ROOT / "data" / "movielens"),
                "--tag", "movielens",
                "--models", *models,
                "--epochs", str(args.epochs),
                "--batch_size", str(args.batch_size),
                "--eval_users", str(args.eval_users),
            ]
        )
        summary["runs"].append({"name": "movielens_small", "exit": code})
        # Alias for UI / docs
        src = RESULTS / "experiment_movielens.json"
        if src.exists():
            (RESULTS / "experiment_movies.json").write_text(
                src.read_text(encoding="utf-8"), encoding="utf-8"
            )
        # Alias mf_sem checkpoint for Streamlit picker
        src_ckpt = CKPT / "movielens_mf_sem.pt"
        dst_ckpt = CKPT / "movies_mf_sem.pt"
        if src_ckpt.exists():
            dst_ckpt.write_bytes(src_ckpt.read_bytes())
            print(f"UI checkpoint -> {dst_ckpt}")

    ml1m = ROOT / "data" / "movielens_1m"
    if not args.skip_1m and (ml1m / "ratings.dat").exists():
        code = run(
            [
                py, train,
                "--dataset", "movies",
                "--data_dir", str(ml1m),
                "--tag", "movielens_1m",
                "--models", *models,
                "--epochs", str(args.epochs),
                "--batch_size", str(args.batch_size),
                "--eval_users", str(args.eval_users),
            ]
        )
        summary["runs"].append({"name": "movielens_1m", "exit": code})
    else:
        print("Skip ml-1m (missing data/movielens_1m/ratings.dat)")

    books = ROOT / "data" / "amazon_books.jsonl"
    if not args.skip_books and books.exists():
        code = run(
            [
                py, train,
                "--dataset", "books",
                "--books_file", str(books),
                "--tag", "amazon_books",
                "--models", "mf", "mf+sem", "lightgcn", "lightgcn+sem", "semantic_only",
                "--epochs", str(args.epochs),
                "--batch_size", str(min(args.batch_size, 2048)),
                "--eval_users", str(args.eval_users),
                "--max_book_rows", "150000",
            ]
        )
        summary["runs"].append({"name": "amazon_books", "exit": code})
    else:
        print("Skip books (missing data/amazon_books.jsonl)")

    out = RESULTS / "full_training_summary.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSummary -> {out}")
    print("Result files:", sorted(p.name for p in RESULTS.glob("experiment_*.json")))
    print("Checkpoints:", sorted(p.name for p in CKPT.glob("*.pt")))


if __name__ == "__main__":
    main()
