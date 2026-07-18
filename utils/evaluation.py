"""Evaluation utilities with warm / cold-start breakdown."""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from utils.metrics import f1_at_k, hit_rate_at_k, ndcg_at_k, precision_at_k, recall_at_k


class RecommenderEvaluator:
    def __init__(
        self,
        test_data: List[Tuple[int, int, float]],
        cold_items: Optional[Set[int]] = None,
        rating_threshold: float = 4.0,
    ):
        self.cold_items = cold_items or set()
        self.user_items: Dict[int, Set[int]] = defaultdict(set)
        self.user_cold_items: Dict[int, Set[int]] = defaultdict(set)
        self.user_warm_items: Dict[int, Set[int]] = defaultdict(set)

        for user_id, item_id, rating in test_data:
            if rating < rating_threshold:
                continue
            self.user_items[user_id].add(item_id)
            if item_id in self.cold_items:
                self.user_cold_items[user_id].add(item_id)
            else:
                self.user_warm_items[user_id].add(item_id)

    def evaluate(
        self,
        recommender,
        ks: List[int] = None,
        n_users: Optional[int] = None,
        mode: str = "all",
        n_neg_samples: Optional[int] = None,
        n_items: Optional[int] = None,
        seed: int = 42,
    ) -> Dict[str, float]:
        """
        mode: all | warm | cold
        n_neg_samples: if set (e.g. 100), rank each positive against
            n_neg_samples random negatives (He et al. 2017 protocol).
        """
        ks = ks or [5, 10]
        if mode == "cold":
            truth_map = self.user_cold_items
        elif mode == "warm":
            truth_map = self.user_warm_items
        else:
            truth_map = self.user_items

        user_ids = [u for u, items in truth_map.items() if items]
        rng = np.random.default_rng(seed)
        if n_users is not None and n_users < len(user_ids):
            user_ids = list(rng.choice(user_ids, size=n_users, replace=False))

        # Item cold-start: rank ONLY within cold candidates.
        item_filter = list(self.cold_items) if mode == "cold" and self.cold_items else None

        buckets = defaultdict(list)
        max_k = max(ks)
        for user_id in user_ids:
            truth = set(truth_map[user_id])
            filter_for_user = item_filter

            # Sampled-negative protocol (warm/all): 1 positive + N negatives
            if n_neg_samples is not None and mode != "cold" and n_items is not None:
                pos = next(iter(truth))
                seen = set(truth)
                interactions = getattr(recommender, "user_item_history", None)
                if interactions is not None:
                    seen |= set(interactions.get(user_id, []))
                negs: List[int] = []
                while len(negs) < n_neg_samples:
                    j = int(rng.integers(0, n_items))
                    if j not in seen and j not in negs:
                        negs.append(j)
                filter_for_user = [pos] + negs
                truth = {pos}

            try:
                recs = recommender.recommend(
                    user_id, top_k=max_k, item_filter=filter_for_user
                )
                pred = [i for i, _ in recs]
            except TypeError:
                recs = recommender.recommend(user_id, top_k=max_k)
                pred = [i for i, _ in recs]
                if filter_for_user is not None:
                    allowed = set(filter_for_user)
                    pred = [i for i in pred if i in allowed]
            except Exception as e:
                print(f"Eval error user {user_id}: {e}")
                continue
            for k in ks:
                buckets[f"precision@{k}"].append(precision_at_k(pred, truth, k))
                buckets[f"recall@{k}"].append(recall_at_k(pred, truth, k))
                buckets[f"ndcg@{k}"].append(ndcg_at_k(pred, truth, k))
                buckets[f"hit_rate@{k}"].append(hit_rate_at_k(pred, truth, k))
                buckets[f"f1@{k}"].append(f1_at_k(pred, truth, k))

        return {k: float(np.mean(v)) if v else 0.0 for k, v in buckets.items()}

    def evaluate_all_modes(
        self,
        recommender,
        ks=None,
        n_users=None,
        n_neg_samples: Optional[int] = None,
        n_items: Optional[int] = None,
    ) -> Dict[str, Dict[str, float]]:
        return {
            "all": self.evaluate(
                recommender,
                ks=ks,
                n_users=n_users,
                mode="all",
                n_neg_samples=n_neg_samples,
                n_items=n_items,
            ),
            "warm": self.evaluate(
                recommender,
                ks=ks,
                n_users=n_users,
                mode="warm",
                n_neg_samples=n_neg_samples,
                n_items=n_items,
            ),
            "cold": self.evaluate(recommender, ks=ks, n_users=n_users, mode="cold"),
        }


def print_metrics(metrics: Dict[str, float], title: str = "EVALUATION RESULTS"):
    print("\n" + "=" * 50)
    print(title)
    print("=" * 50)
    for k, v in sorted(metrics.items()):
        print(f"  {k:20s}: {v:.4f}")
    print("=" * 50 + "\n")
