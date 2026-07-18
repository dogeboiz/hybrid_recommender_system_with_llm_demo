"""Basic usage example for HybridRecommender (synthetic toy data)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.hybrid_recommender import ColdStartRecommender, HybridRecommender


def main():
    n_users, n_items = 50, 30
    rng = np.random.default_rng(42)
    users = rng.integers(0, n_users, size=400)
    items = rng.integers(0, n_items, size=400)

    rec = HybridRecommender(
        n_users=n_users,
        n_items=n_items,
        cf_embedding_dim=32,
        backbone="mf",
        use_semantic=True,
        use_rag=True,
        device="cpu",
    )
    for i in range(n_items):
        rec.add_item_metadata(
            i,
            description=f"Item {i} about theme {i % 5} adventure drama",
            item_type="movie",
        )
    rec.build_semantic_features("movie")
    rec.explanation_gen.build_index()
    losses = rec.train_bpr(users, items, epochs=5, batch_size=128, lr=1e-2)
    print("Final losses:", losses[-3:])

    top = rec.recommend(0, top_k=5)
    print("Top-5 for user 0:", top)
    explained = rec.recommend_with_explanations(0, top_k=2)
    for row in explained:
        print(row)

    cold = ColdStartRecommender(
        n_users=n_users,
        n_items=n_items,
        use_semantic=True,
        use_rag=False,
        device="cpu",
    )
    for i in range(n_items):
        cold.add_item_metadata(i, f"Item {i} theme {i % 5}", item_type="movie")
    cold.build_semantic_features("movie")
    print("Cold-start:", cold.recommend_for_new_user([0, 5], top_k=5))


if __name__ == "__main__":
    main()
