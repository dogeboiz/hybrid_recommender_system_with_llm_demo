"""
Re-evaluate saved checkpoints with both full-catalog and 100-neg protocols.
Run after training to produce defense-ready comparison tables.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
from models.hybrid_recommender import HybridRecommender, SemanticOnlyRecommender
from data_processing.movie_data import MovieLensDataProcessor
from data_processing.book_data import AmazonBooksDataProcessor
from utils.evaluation import RecommenderEvaluator, print_metrics


def load_movies(data_dir: Path):
    processor = MovieLensDataProcessor(str(data_dir))
    processor.load_data()
    processor.preprocess(config.MIN_RATINGS_PER_USER, config.MIN_RATINGS_PER_ITEM)
    train_df, test_df = processor.get_train_test_split(
        test_ratio=config.TEST_RATIO,
        leave_one_out=config.LEAVE_ONE_OUT,
        cold_start_ratio=config.COLD_START_ITEM_RATIO,
        seed=config.SEED,
    )
    test = list(
        zip(
            test_df["userId"].astype(int),
            test_df["itemId"].astype(int),
            test_df["rating"].astype(float),
        )
    )
    evaluator = RecommenderEvaluator(
        test, cold_items=processor.cold_items, rating_threshold=config.POSITIVE_RATING_THRESHOLD
    )
    return processor, evaluator


def load_books(books_file: Path, max_rows: int = 150000):
    processor = AmazonBooksDataProcessor(str(books_file), max_rows=max_rows)
    processor.load_data()
    processor.preprocess(config.MIN_RATINGS_PER_USER, config.MIN_RATINGS_PER_ITEM)
    train_df, test_df = processor.get_train_test_split(
        test_ratio=config.TEST_RATIO,
        leave_one_out=config.LEAVE_ONE_OUT,
        cold_start_ratio=config.COLD_START_ITEM_RATIO,
        seed=config.SEED,
    )
    test = list(
        zip(
            test_df["userId"].astype(int),
            test_df["itemId"].astype(int),
            test_df["rating"].astype(float),
        )
    )
    evaluator = RecommenderEvaluator(
        test, cold_items=processor.cold_items, rating_threshold=config.POSITIVE_RATING_THRESHOLD
    )
    return processor, evaluator


def eval_ckpt(path: Path, evaluator: RecommenderEvaluator, n_users: int = 500):
    model = HybridRecommender.from_checkpoint(
        str(path), device=config.DEVICE, use_rag=False, encoder_name=config.LLM_ENCODER_NAME
    )
    full = evaluator.evaluate_all_modes(
        model, ks=config.EVALUATION_KS, n_users=n_users, n_neg_samples=None, n_items=None
    )
    sampled = evaluator.evaluate_all_modes(
        model,
        ks=config.EVALUATION_KS,
        n_users=n_users,
        n_neg_samples=config.EVAL_NEG_SAMPLES,
        n_items=getattr(model, "n_items", None),
    )
    return {"full_catalog": full, "sampled_100neg": sampled}


def main():
    out = {}
    ckpt_dir = Path(config.CHECKPOINT_DIR)
    jobs = [
        ("movielens", ROOT / "data" / "movielens", "movies", None),
        ("movielens_1m", ROOT / "data" / "movielens_1m", "movies", None),
        ("amazon_books", ROOT / "data" / "amazon_books.jsonl", "books", 150000),
    ]
    for tag, data_path, kind, max_rows in jobs:
        if kind == "movies":
            if not (data_path / "ratings.csv").exists() and not (data_path / "ratings.dat").exists():
                print(f"Skip {tag}: missing data")
                continue
            processor, evaluator = load_movies(data_path)
        else:
            if not data_path.exists():
                print(f"Skip {tag}: missing books file")
                continue
            processor, evaluator = load_books(data_path, max_rows=max_rows or 150000)

        out[tag] = {}
        for ckpt in sorted(ckpt_dir.glob(f"{tag}_*.pt")):
            name = ckpt.stem.replace(f"{tag}_", "")
            print(f"\n=== {tag} / {name} ===")
            metrics = eval_ckpt(ckpt, evaluator)
            out[tag][name] = metrics
            print_metrics(metrics["sampled_100neg"]["warm"], title=f"{name} warm@100neg")
            print_metrics(metrics["full_catalog"]["cold"], title=f"{name} cold@candidates")

    dest = Path(config.RESULTS_DIR) / "defense_metrics.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nWrote {dest}")


if __name__ == "__main__":
    main()
