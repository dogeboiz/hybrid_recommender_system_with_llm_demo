"""
MovieLens data loading (ml-latest-small CSV or ml-1m dat files).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from data_processing.splits import (
    leave_one_out_split,
    mark_cold_start_items,
    random_split,
)


class MovieLensDataProcessor:
    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)
        self.ratings_df: Optional[pd.DataFrame] = None
        self.movies_df: Optional[pd.DataFrame] = None
        self.user_id_map: Dict[int, int] = {}
        self.item_id_map: Dict[int, int] = {}
        self.reverse_user_map: Dict[int, int] = {}
        self.reverse_item_map: Dict[int, int] = {}
        self.n_users = 0
        self.n_items = 0
        self.cold_items: set = set()

    def load_data(self):
        ratings_csv = self.data_dir / "ratings.csv"
        movies_csv = self.data_dir / "movies.csv"
        ratings_dat = self.data_dir / "ratings.dat"
        movies_dat = self.data_dir / "movies.dat"

        if ratings_csv.exists() and movies_csv.exists():
            self.ratings_df = pd.read_csv(ratings_csv)
            self.movies_df = pd.read_csv(movies_csv)
            if "timestamp" not in self.ratings_df.columns:
                self.ratings_df["timestamp"] = 0
        elif ratings_dat.exists() and movies_dat.exists():
            self.ratings_df = pd.read_csv(
                ratings_dat,
                sep="::",
                engine="python",
                names=["userId", "movieId", "rating", "timestamp"],
            )
            self.movies_df = pd.read_csv(
                movies_dat,
                sep="::",
                engine="python",
                names=["movieId", "title", "genres"],
                encoding="latin-1",
            )
        else:
            raise FileNotFoundError(
                f"MovieLens files not found in {self.data_dir}. "
                "Place ratings.csv+movies.csv (ml-latest-small) or "
                "ratings.dat+movies.dat (ml-1m)."
            )
        print(f"Loaded {len(self.ratings_df)} ratings, {len(self.movies_df)} movies")

    def preprocess(
        self,
        min_ratings_per_user: int = 10,
        min_ratings_per_item: int = 5,
    ):
        assert self.ratings_df is not None
        user_counts = self.ratings_df.groupby("userId").size()
        valid_users = user_counts[user_counts >= min_ratings_per_user].index
        self.ratings_df = self.ratings_df[self.ratings_df["userId"].isin(valid_users)]

        item_counts = self.ratings_df.groupby("movieId").size()
        valid_items = item_counts[item_counts >= min_ratings_per_item].index
        self.ratings_df = self.ratings_df[self.ratings_df["movieId"].isin(valid_items)]

        unique_users = sorted(self.ratings_df["userId"].unique())
        unique_items = sorted(self.ratings_df["movieId"].unique())
        self.user_id_map = {o: i for i, o in enumerate(unique_users)}
        self.item_id_map = {o: i for i, o in enumerate(unique_items)}
        self.reverse_user_map = {v: k for k, v in self.user_id_map.items()}
        self.reverse_item_map = {v: k for k, v in self.item_id_map.items()}
        self.n_users = len(unique_users)
        self.n_items = len(unique_items)

        self.ratings_df = self.ratings_df.copy()
        self.ratings_df["userId"] = self.ratings_df["userId"].map(self.user_id_map)
        self.ratings_df["movieId"] = self.ratings_df["movieId"].map(self.item_id_map)
        self.ratings_df = self.ratings_df.rename(columns={"movieId": "itemId"})
        print(f"After preprocess: {self.n_users} users, {self.n_items} items")

    def get_train_test_split(
        self,
        test_ratio: float = 0.2,
        leave_one_out: bool = True,
        cold_start_ratio: float = 0.10,
        seed: int = 42,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        assert self.ratings_df is not None
        if leave_one_out:
            train_df, test_df = leave_one_out_split(
                self.ratings_df,
                user_col="userId",
                item_col="itemId",
                time_col="timestamp",
                seed=seed,
            )
        else:
            train_df, test_df = random_split(self.ratings_df, test_ratio, seed)

        if cold_start_ratio > 0:
            train_df, test_df, self.cold_items = mark_cold_start_items(
                train_df, test_df, item_col="itemId", cold_ratio=cold_start_ratio, seed=seed
            )
            # remap cold item ids to mapped space already
            print(f"Cold-start items: {len(self.cold_items)}")
        return train_df, test_df

    def get_item_text(self, mapped_item_id: int) -> str:
        orig = self.reverse_item_map.get(mapped_item_id)
        if orig is None or self.movies_df is None:
            return f"movie {mapped_item_id}"
        row = self.movies_df[self.movies_df["movieId"] == orig]
        if len(row) == 0:
            return f"movie {mapped_item_id}"
        r = row.iloc[0]
        return f"{r.get('title', '')}. Genres: {r.get('genres', '')}"

    def iter_item_metadata(self) -> List[Tuple[int, str]]:
        out = []
        for mapped_id in range(self.n_items):
            out.append((mapped_id, self.get_item_text(mapped_id)))
        return out

    def dataset_stats(self, train_df: pd.DataFrame, test_df: pd.DataFrame) -> Dict:
        n_inter = len(train_df) + len(test_df)
        sparsity = 1.0 - n_inter / max(self.n_users * self.n_items, 1)
        return {
            "dataset": "MovieLens",
            "n_users": self.n_users,
            "n_items": self.n_items,
            "n_train": len(train_df),
            "n_test": len(test_df),
            "n_cold_items": len(self.cold_items),
            "sparsity": round(sparsity, 6),
        }
