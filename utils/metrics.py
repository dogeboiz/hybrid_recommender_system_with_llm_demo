"""Ranking metrics for recommender evaluation."""
from __future__ import annotations

from typing import List, Sequence, Set

import numpy as np


def precision_at_k(pred: Sequence[int], truth: Set[int], k: int) -> float:
    if k <= 0:
        return 0.0
    pred_k = list(pred)[:k]
    if not pred_k:
        return 0.0
    return len(set(pred_k) & truth) / len(pred_k)


def recall_at_k(pred: Sequence[int], truth: Set[int], k: int) -> float:
    if not truth:
        return 0.0
    pred_k = list(pred)[:k]
    return len(set(pred_k) & truth) / len(truth)


def hit_rate_at_k(pred: Sequence[int], truth: Set[int], k: int) -> float:
    pred_k = list(pred)[:k]
    return 1.0 if set(pred_k) & truth else 0.0


def ndcg_at_k(pred: Sequence[int], truth: Set[int], k: int) -> float:
    pred_k = list(pred)[:k]
    dcg = 0.0
    for i, item in enumerate(pred_k):
        if item in truth:
            dcg += 1.0 / np.log2(i + 2)
    n_rel = min(len(truth), k)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(n_rel))
    return float(dcg / idcg) if idcg > 0 else 0.0


def f1_at_k(pred: Sequence[int], truth: Set[int], k: int) -> float:
    p = precision_at_k(pred, truth, k)
    r = recall_at_k(pred, truth, k)
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0
