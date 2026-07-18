"""
Training + multi-baseline experiments for the hybrid recommender.
Optimized for CUDA (RTX 4070): large BPR batches, AMP, cudnn.benchmark.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
from data_processing.book_data import AmazonBooksDataProcessor
from data_processing.movie_data import MovieLensDataProcessor
from data_processing.splits import positive_pairs
from models.hybrid_recommender import HybridRecommender, SemanticOnlyRecommender
from utils.evaluation import RecommenderEvaluator, print_metrics


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        if config.CUDNN_BENCHMARK:
            torch.backends.cudnn.benchmark = True


def attach_metadata(recommender: HybridRecommender, processor, item_type: str):
    for item_id, text in processor.iter_item_metadata():
        recommender.add_item_metadata(item_id, text, item_type=item_type)
    if recommender.use_semantic:
        print("Encoding item metadata (frozen SentenceTransformer)...")
        recommender.build_semantic_features(item_type=item_type, batch_size=128)
    if recommender.use_rag and hasattr(recommender.explanation_gen, "build_index"):
        print("Building FAISS RAG index...")
        recommender.explanation_gen.build_index(batch_size=128)


def run_one_model(
    name: str,
    backbone: str,
    use_semantic: bool,
    n_users: int,
    n_items: int,
    train_u: np.ndarray,
    train_i: np.ndarray,
    processor,
    item_type: str,
    evaluator: RecommenderEvaluator,
    args,
    gate_mode: str = "learnable",
) -> dict:
    print("\n" + "#" * 60)
    print(
        f"Training: {name}  backbone={backbone}  semantic={use_semantic}  gate={gate_mode}"
    )
    print("#" * 60)

    if name == "semantic_only":
        # Train a tiny MF+sem just to populate bridge, then wrap
        bridge_host = HybridRecommender(
            n_users=n_users,
            n_items=n_items,
            cf_embedding_dim=config.CF_EMBEDDING_DIM,
            backbone="mf",
            use_semantic=True,
            use_rag=False,
            device=args.device,
            use_amp=False,
            encoder_name=config.LLM_ENCODER_NAME,
            gate_mode="learnable",
        )
        attach_metadata(bridge_host, processor, item_type)
        for u, i in zip(train_u, train_i):
            bridge_host.add_user_item_interaction(int(u), int(i))
        model = SemanticOnlyRecommender(
            bridge_host.semantic_bridge, item_type, bridge_host.user_item_history
        )
        losses = []
    else:
        model = HybridRecommender(
            n_users=n_users,
            n_items=n_items,
            cf_embedding_dim=config.CF_EMBEDDING_DIM,
            backbone=backbone,
            use_semantic=use_semantic,
            use_rag=args.use_rag and name.endswith("+sem"),
            n_layers=config.LIGHTGCN_LAYERS,
            device=args.device,
            use_amp=config.USE_AMP and args.device.startswith("cuda"),
            encoder_name=config.LLM_ENCODER_NAME,
            gate_mode=gate_mode if use_semantic else "none",
        )
        attach_metadata(model, processor, item_type)
        losses = model.train_bpr(
            train_u,
            train_i,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=config.WEIGHT_DECAY,
            batch_size=args.batch_size,
            num_workers=0 if args.device.startswith("cuda") else config.NUM_WORKERS,
            pin_memory=config.PIN_MEMORY and args.device.startswith("cuda"),
            patience=config.EARLY_STOP_PATIENCE,
            n_neg=config.NEG_PER_POS,
        )

    metrics = evaluator.evaluate_all_modes(
        model,
        ks=config.EVALUATION_KS,
        n_users=args.eval_users,
        n_neg_samples=getattr(config, "EVAL_NEG_SAMPLES", None),
        n_items=getattr(model, "n_items", None),
    )
    for mode, m in metrics.items():
        print_metrics(m, title=f"{name} / {mode}")

    ckpt_dir = Path(config.CHECKPOINT_DIR)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if hasattr(model, "save"):
        catalog = {}
        if hasattr(processor, "iter_item_metadata"):
            for iid, text in processor.iter_item_metadata():
                # Movies: "... Genres: ..."; Books: "Title. body..."
                if "Genres:" in text:
                    title = text.split(". Genres:")[0].strip()
                    genres = text.split("Genres:")[-1].strip()
                else:
                    title = text.split(".")[0].strip()[:100] or f"Item {iid}"
                    genres = ""
                catalog[str(iid)] = {
                    "title": title,
                    "text": text,
                    "genres": genres,
                }
        extra = {
            "catalog": catalog,
            "reverse_item_map": getattr(processor, "reverse_item_map", {}),
            "reverse_user_map": getattr(processor, "reverse_user_map", {}),
            "cold_items": list(getattr(processor, "cold_items", set())),
            "dataset": args.dataset if hasattr(args, "dataset") else "movies",
        }
        model.save(
            str(ckpt_dir / f"{args.tag}_{name.replace('+', '_')}.pt"),
            extra=extra,
        )

    return {
        "name": name,
        "backbone": backbone,
        "use_semantic": use_semantic,
        "gate_mode": gate_mode,
        "losses": losses[-5:] if losses else [],
        "metrics": metrics,
    }


def load_movies(args):
    processor = MovieLensDataProcessor(args.data_dir)
    processor.load_data()
    processor.preprocess(config.MIN_RATINGS_PER_USER, config.MIN_RATINGS_PER_ITEM)
    train_df, test_df = processor.get_train_test_split(
        test_ratio=config.TEST_RATIO,
        leave_one_out=config.LEAVE_ONE_OUT,
        cold_start_ratio=config.COLD_START_ITEM_RATIO,
        seed=config.SEED,
    )
    return processor, train_df, test_df, "movie"


def load_books(args):
    processor = AmazonBooksDataProcessor(args.books_file, max_rows=args.max_book_rows)
    processor.load_data()
    processor.preprocess(config.MIN_RATINGS_PER_USER, config.MIN_RATINGS_PER_ITEM)
    train_df, test_df = processor.get_train_test_split(
        test_ratio=config.TEST_RATIO,
        leave_one_out=config.LEAVE_ONE_OUT,
        cold_start_ratio=config.COLD_START_ITEM_RATIO,
        seed=config.SEED,
    )
    return processor, train_df, test_df, "book"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["movies", "books", "both"], default="movies")
    parser.add_argument("--data_dir", default=config.MOVIES_DIR)
    parser.add_argument("--books_file", default=config.BOOKS_FILE)
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--batch_size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--device", default=config.DEVICE)
    parser.add_argument("--eval_users", type=int, default=None)
    parser.add_argument("--max_book_rows", type=int, default=200000)
    parser.add_argument("--use_rag", action="store_true", default=False)
    parser.add_argument(
        "--tag",
        type=str,
        default="",
        help="Optional tag for result/checkpoint filenames (e.g. ml1m)",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["mf", "mf+sem", "lightgcn", "lightgcn+sem", "semantic_only"],
        help="Baselines / proposed models to run",
    )
    args = parser.parse_args()
    set_seed(config.SEED)
    if not getattr(args, "tag", ""):
        # auto-tag from data_dir name
        args.tag = Path(args.data_dir).name if args.dataset == "movies" else "books"

    print(f"Device: {args.device}")
    if args.device.startswith("cuda") and torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    datasets = []
    if args.dataset in ("movies", "both"):
        datasets.append(("movies", load_movies))
    if args.dataset in ("books", "both"):
        datasets.append(("books", load_books))

    all_results = {}
    for ds_name, loader in datasets:
        print("=" * 60)
        print(f"DATASET: {ds_name}")
        print("=" * 60)
        try:
            processor, train_df, test_df, item_type = loader(args)
        except FileNotFoundError as e:
            print(f"Skip {ds_name}: {e}")
            continue

        stats = processor.dataset_stats(train_df, test_df)
        stats["data_dir"] = str(args.data_dir) if ds_name == "movies" else str(args.books_file)
        stats["tag"] = args.tag
        print(json.dumps(stats, indent=2))

        train_u, train_i = positive_pairs(
            train_df,
            user_col="userId",
            item_col="itemId",
            rating_col="rating",
            threshold=config.POSITIVE_RATING_THRESHOLD,
        )
        test_data = [
            (int(r.userId), int(r.itemId), float(r.rating))
            for r in test_df.itertuples(index=False)
        ]
        evaluator = RecommenderEvaluator(
            test_data,
            cold_items=processor.cold_items,
            rating_threshold=config.POSITIVE_RATING_THRESHOLD,
        )

        spec = {
            # name -> (display_name, backbone, use_semantic, gate_mode)
            "mf": ("mf", "mf", False, "none"),
            "mf+sem": ("mf+sem", "mf", True, "learnable"),
            "mf+sem_ungated": ("mf+sem_ungated", "mf", True, "fixed"),
            "lightgcn": ("lightgcn", "lightgcn", False, "none"),
            "lightgcn+sem": ("lightgcn+sem", "lightgcn", True, "learnable"),
            "lightgcn+sem_ungated": ("lightgcn+sem_ungated", "lightgcn", True, "fixed"),
            "semantic_only": ("semantic_only", "mf", True, "learnable"),
        }

        ds_results = []
        for key in args.models:
            if key not in spec:
                print(f"Unknown model {key}, skip")
                continue
            name, backbone, use_sem, gate_mode = spec[key]
            result = run_one_model(
                name,
                backbone,
                use_sem,
                processor.n_users,
                processor.n_items,
                train_u,
                train_i,
                processor,
                item_type,
                evaluator,
                args,
                gate_mode=gate_mode,
            )
            ds_results.append(result)
        all_results[ds_name] = {"stats": stats, "models": ds_results}

    out_dir = Path(config.RESULTS_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or args.dataset
    out_path = out_dir / f"experiment_{tag}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved results -> {out_path}")


if __name__ == "__main__":
    main()
