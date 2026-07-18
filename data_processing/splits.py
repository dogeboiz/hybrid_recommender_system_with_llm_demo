"""
Shared split / cold-start protocol for MovieLens and Amazon Books.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd


def leave_one_out_split(
    ratings: pd.DataFrame,
    user_col: str = "userId",
    item_col: str = "itemId",
    rating_col: str = "rating",
    time_col: Optional[str] = None,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """For each user with >=2 interactions, hold out one item for test."""
    rng = np.random.default_rng(seed)
    train_rows, test_rows = [], []
    for uid, g in ratings.groupby(user_col):
        g = g.sort_values(time_col) if time_col and time_col in g.columns else g
        if len(g) < 2:
            train_rows.append(g)
            continue
        if time_col and time_col in g.columns:
            test_idx = g.index[-1]
        else:
            test_idx = rng.choice(g.index)
        test_rows.append(g.loc[[test_idx]])
        train_rows.append(g.drop(index=test_idx))
    train_df = pd.concat(train_rows, ignore_index=True)
    test_df = pd.concat(test_rows, ignore_index=True)
    return train_df, test_df


def random_split(
    ratings: pd.DataFrame,
    test_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    mask = rng.random(len(ratings)) < test_ratio
    return ratings.loc[~mask].copy(), ratings.loc[mask].copy()


def mark_cold_start_items(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    item_col: str = "itemId",
    cold_ratio: float = 0.10,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, Set[int]]:
    """
    Move all interactions of a random cold_ratio of items from train into test,
    so those items have no training interactions (item cold-start).
    """
    rng = np.random.default_rng(seed)
    all_items = np.array(sorted(set(train_df[item_col].unique()) | set(test_df[item_col].unique())))
    n_cold = max(1, int(len(all_items) * cold_ratio))
    cold_items = set(rng.choice(all_items, size=n_cold, replace=False).tolist())

    cold_train = train_df[train_df[item_col].isin(cold_items)]
    warm_train = train_df[~train_df[item_col].isin(cold_items)]
    new_test = pd.concat([test_df, cold_train], ignore_index=True)
    return warm_train.reset_index(drop=True), new_test.reset_index(drop=True), cold_items


def build_user_pos_dict(
    df: pd.DataFrame,
    user_col: str = "userId",
    item_col: str = "itemId",
    rating_col: str = "rating",
    threshold: float = 4.0,
) -> Dict[int, Set[int]]:
    pos: Dict[int, Set[int]] = {}
    for _, row in df.iterrows():
        if float(row[rating_col]) >= threshold:
            pos.setdefault(int(row[user_col]), set()).add(int(row[item_col]))
    return pos


def positive_pairs(
    df: pd.DataFrame,
    user_col: str = "userId",
    item_col: str = "itemId",
    rating_col: str = "rating",
    threshold: float = 4.0,
) -> Tuple[np.ndarray, np.ndarray]:
    pos = df[df[rating_col] >= threshold]
    return pos[user_col].to_numpy(dtype=np.int64), pos[item_col].to_numpy(dtype=np.int64)
