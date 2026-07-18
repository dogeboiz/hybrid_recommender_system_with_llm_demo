"""
Amazon Books data loading (JSON list or JSONL reviews).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from data_processing.splits import leave_one_out_split, mark_cold_start_items, random_split


class AmazonBooksDataProcessor:
    def __init__(self, data_file: str, max_rows: Optional[int] = 200_000):
        self.data_file = Path(data_file)
        self.max_rows = max_rows
        self.ratings_df: Optional[pd.DataFrame] = None
        self.user_id_map: Dict = {}
        self.item_id_map: Dict = {}
        self.reverse_user_map: Dict = {}
        self.reverse_item_map: Dict = {}
        self.n_users = 0
        self.n_items = 0
        self.cold_items: set = set()
        self._item_text_cache: Dict[int, str] = {}

    def load_data(self, format: str = "auto"):
        if not self.data_file.exists():
            raise FileNotFoundError(
                f"Amazon Books file not found: {self.data_file}. "
                "Use JSON/JSONL reviews from the Amazon reviews datasets."
            )
        records = []
        suffix = self.data_file.suffix.lower()
        if format == "auto":
            format = "jsonl" if suffix in {".jsonl", ".gz"} else "json"

        if format == "jsonl" or suffix == ".jsonl":
            with open(self.data_file, "r", encoding="utf-8") as f:
                for line in f:
                    if self.max_rows and len(records) >= self.max_rows:
                        break
                    line = line.strip()
                    if not line:
                        continue
                    item = json.loads(line)
                    records.append(self._parse_record(item))
        else:
            with open(self.data_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                data = list(data.values()) if data else []
            for item in data:
                if self.max_rows and len(records) >= self.max_rows:
                    break
                records.append(self._parse_record(item))

        self.ratings_df = pd.DataFrame([r for r in records if r is not None])
        print(f"Loaded {len(self.ratings_df)} book reviews")

    @staticmethod
    def _parse_record(item: dict) -> Optional[dict]:
        uid = item.get("reviewerID") or item.get("userId")
        iid = item.get("asin") or item.get("itemId")
        rating = item.get("overall") or item.get("rating")
        if uid is None or iid is None or rating is None:
            return None
        return {
            "userId": uid,
            "itemId": iid,
            "rating": float(rating),
            "reviewText": item.get("reviewText", "") or "",
            "summary": item.get("summary", "") or "",
            "timestamp": item.get("unixReviewTime", 0) or 0,
        }

    def preprocess(
        self,
        min_ratings_per_user: int = 10,
        min_ratings_per_item: int = 10,
    ):
        assert self.ratings_df is not None
        user_counts = self.ratings_df.groupby("userId").size()
        valid_users = user_counts[user_counts >= min_ratings_per_user].index
        self.ratings_df = self.ratings_df[self.ratings_df["userId"].isin(valid_users)]

        item_counts = self.ratings_df.groupby("itemId").size()
        valid_items = item_counts[item_counts >= min_ratings_per_item].index
        self.ratings_df = self.ratings_df[self.ratings_df["itemId"].isin(valid_items)]

        unique_users = sorted(self.ratings_df["userId"].unique())
        unique_items = sorted(self.ratings_df["itemId"].unique())
        self.user_id_map = {o: i for i, o in enumerate(unique_users)}
        self.item_id_map = {o: i for i, o in enumerate(unique_items)}
        self.reverse_user_map = {v: k for k, v in self.user_id_map.items()}
        self.reverse_item_map = {v: k for k, v in self.item_id_map.items()}
        self.n_users = len(unique_users)
        self.n_items = len(unique_items)

        self.ratings_df = self.ratings_df.copy()
        self.ratings_df["userId"] = self.ratings_df["userId"].map(self.user_id_map)
        self.ratings_df["itemId"] = self.ratings_df["itemId"].map(self.item_id_map)

        # build item text: ưu tiên summary ngắn làm "title", review làm snippet
        for iid, g in self.ratings_df.groupby("itemId"):
            summaries = [
                s.strip()
                for s in g["summary"].tolist()
                if isinstance(s, str) and s.strip()
            ]
            reviews = [
                r.strip()
                for r in g["reviewText"].tolist()
                if isinstance(r, str) and r.strip()
            ]
            asin = self.reverse_item_map.get(int(iid), "")
            # Title = most common / first non-empty summary (≤80 chars)
            title = summaries[0][:80] if summaries else f"Book {asin or iid}"
            # Deduplicate very similar titles later in UI; keep rich text for encoding
            body_parts = []
            if summaries:
                body_parts.append(". ".join(summaries[:3]))
            if reviews:
                body_parts.append(reviews[0][:400])
            text = f"{title}. " + ". ".join(body_parts)
            self._item_text_cache[int(iid)] = text.strip() or f"book {iid}"

        print(f"After preprocess: {self.n_users} users, {self.n_items} items")

    def get_train_test_split(
        self,
        test_ratio: float = 0.2,
        leave_one_out: bool = True,
        cold_start_ratio: float = 0.10,
        seed: int = 42,
    ):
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
            print(f"Cold-start items: {len(self.cold_items)}")
        return train_df, test_df

    def get_item_text(self, mapped_item_id: int) -> str:
        return self._item_text_cache.get(mapped_item_id, f"book {mapped_item_id}")

    def iter_item_metadata(self) -> List[Tuple[int, str]]:
        return [(i, self.get_item_text(i)) for i in range(self.n_items)]

    def dataset_stats(self, train_df, test_df) -> Dict:
        n_inter = len(train_df) + len(test_df)
        sparsity = 1.0 - n_inter / max(self.n_users * self.n_items, 1)
        return {
            "dataset": "Amazon Books",
            "n_users": self.n_users,
            "n_items": self.n_items,
            "n_train": len(train_df),
            "n_test": len(test_df),
            "n_cold_items": len(self.cold_items),
            "sparsity": round(sparsity, 6),
        }
