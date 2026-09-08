"""
Service layer for the Streamlit demo: movies + books.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

import config
from models.hybrid_recommender import HybridRecommender, ColdStartRecommender

ROOT = Path(__file__).resolve().parent.parent
CKPT_DIR = ROOT / "models" / "checkpoints"
RESULTS_DIR = ROOT / "output" / "results"


def list_checkpoints() -> List[Path]:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    return sorted(CKPT_DIR.glob("*.pt"))


def pick_checkpoint(domain: str, ckpts: Optional[List[Path]] = None) -> Optional[Path]:
    """domain: 'movie' | 'book'."""
    ckpts = ckpts or list_checkpoints()
    by_name = {p.name: p for p in ckpts}
    if domain == "book":
        preferred = [
            "amazon_books_mf_sem.pt",
            "amazon_books_lightgcn_sem.pt",
            "books_mf_sem.pt",
        ]
    else:
        preferred = [
            "movies_mf_sem.pt",
            "movielens_mf_sem.pt",
            "movies_lightgcn_sem.pt",
            "movielens_lightgcn_sem.pt",
        ]
    for name in preferred:
        if name in by_name:
            return by_name[name]
    # fallback: any matching substring
    key = "book" if domain == "book" else "movie"
    for p in ckpts:
        if key in p.name.lower() and "sem" in p.name:
            return p
    for p in ckpts:
        if key in p.name.lower():
            return p
    return None


def load_results_summary() -> Optional[dict]:
    path = RESULTS_DIR / "experiment_movies.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


class DemoEngine:
    """Wraps a trained HybridRecommender for movies or books."""

    def __init__(
        self,
        checkpoint: Path,
        device: Optional[str] = None,
        use_rag: bool = True,
        domain: str = "movie",
    ):
        self.device = device or config.DEVICE
        self.checkpoint = Path(checkpoint)
        self.domain = domain  # 'movie' | 'book'
        self.model = HybridRecommender.from_checkpoint(
            str(self.checkpoint),
            device=self.device,
            use_rag=use_rag,
            encoder_name=config.LLM_ENCODER_NAME,
        )
        ckpt = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
        self.catalog: Dict[int, Dict[str, str]] = {
            int(k): v for k, v in ckpt.get("catalog", {}).items()
        }
        if not self.catalog and self.model.item_texts:
            for iid, text in self.model.item_texts.items():
                self.catalog[int(iid)] = self._catalog_entry_from_text(text)
        # Normalize book titles (reviews are long)
        for iid, info in list(self.catalog.items()):
            info["title"] = self._short_title(info.get("title") or info.get("text") or f"Item {iid}")
            if "snippet" not in info:
                info["snippet"] = (info.get("text") or info.get("title") or "")[:220]

        self.reverse_item_map = {
            int(k): v for k, v in (ckpt.get("reverse_item_map") or {}).items()
        }
        self.cold_items = set(ckpt.get("cold_items", []))
        self.item_type = "book" if domain == "book" else "movie"
        if ckpt.get("item_type_default"):
            self.item_type = ckpt["item_type_default"]
        self.meta = {
            "backbone": ckpt.get("backbone"),
            "use_semantic": ckpt.get("use_semantic"),
            "n_users": ckpt.get("n_users"),
            "n_items": ckpt.get("n_items"),
            "path": str(self.checkpoint),
            "domain": self.domain,
            "item_type": self.item_type,
        }

    @staticmethod
    def _catalog_entry_from_text(text: str) -> Dict[str, str]:
        title = text.split(". Genres:")[0].strip() if ". Genres:" in text else text.strip()
        genres = text.split("Genres:")[-1].strip() if "Genres:" in text else ""
        return {"title": title, "text": text, "genres": genres, "snippet": text[:220]}

    @staticmethod
    def _short_title(text: str, max_len: int = 90) -> str:
        t = " ".join((text or "").split())
        if not t:
            return "Untitled"
        # Prefer first sentence-ish chunk
        for sep in [". ", "! ", "? ", " — ", " - "]:
            if sep in t[: max_len + 20]:
                cand = t.split(sep)[0].strip()
                if len(cand) >= 12:
                    t = cand
                    break
        if len(t) > max_len:
            t = t[: max_len - 1].rstrip() + "…"
        return t

    def title(self, item_id: int) -> str:
        info = self.catalog.get(item_id) or {}
        t = info.get("title") or self.model.item_texts.get(item_id, f"Item {item_id}")
        return self._short_title(t)

    def snippet(self, item_id: int) -> str:
        info = self.catalog.get(item_id) or {}
        return info.get("snippet") or (self.model.item_texts.get(item_id, "")[:220])

    def genres(self, item_id: int) -> str:
        return (self.catalog.get(item_id) or {}).get("genres", "")

    def external_id(self, item_id: int) -> str:
        v = self.reverse_item_map.get(item_id)
        return str(v) if v is not None else ""

    def user_ids(self) -> List[int]:
        return sorted(self.model.user_item_history.keys())

    def user_history(self, user_id: int, limit: int = 15) -> List[Dict[str, Any]]:
        items = list(self.model.user_item_history.get(user_id, []))[:limit]
        return [
            {
                "item_id": i,
                "title": self.title(i),
                "genres": self.genres(i),
                "snippet": self.snippet(i),
            }
            for i in items
        ]

    def search_items(
        self, query: str, limit: int = 40, genres: Optional[str] = None
    ) -> List[Tuple[int, str, str]]:
        """Returns (item_id, title, subtitle) — subtitle = genres or snippet."""
        q = (query or "").lower().strip()
        gfilter = (genres or "").lower().strip()
        scored: List[Tuple[int, int, str, str]] = []
        for iid, info in self.catalog.items():
            title = info.get("title", "") or f"Item {iid}"
            gens = info.get("genres", "") or ""
            text = (info.get("text") or info.get("snippet") or "").lower()
            tl, gl = title.lower(), gens.lower()
            subtitle = gens if gens else (info.get("snippet") or "")[:80]
            if gfilter:
                tokens = [t.strip() for t in gl.replace("|", " ").split() if t.strip()]
                blob = f"{gl} {text}"
                if gfilter not in blob and not any(gfilter == t or gfilter in t for t in tokens):
                    continue
            if not q:
                scored.append((0, iid, title, subtitle))
            elif tl.startswith(q):
                scored.append((3, iid, title, subtitle))
            elif q in tl or q in text:
                scored.append((2, iid, title, subtitle))
            elif q in gl:
                scored.append((1, iid, title, subtitle))
        scored.sort(key=lambda x: (-x[0], x[2]))
        return [(i, t, s) for _, i, t, s in scored[:limit]]

    # Back-compat alias
    def search_movies(self, query: str, limit: int = 40, genres: Optional[str] = None):
        return self.search_items(query, limit=limit, genres=genres)

    def popular_items(
        self, limit: int = 30, genres: Optional[str] = None
    ) -> List[Tuple[int, str, str]]:
        """Most-interacted items — used for the empty-search state of the picker."""
        if getattr(self, "_pop_rank", None) is None:
            counts: Dict[int, int] = {}
            for items in self.model.user_item_history.values():
                for i in items:
                    counts[int(i)] = counts.get(int(i), 0) + 1
            self._pop_rank: List[int] = [
                i for i, _ in sorted(counts.items(), key=lambda kv: -kv[1])
            ]
            if not self._pop_rank:
                self._pop_rank = sorted(self.catalog.keys())

        gfilter = (genres or "").lower().strip()
        out: List[Tuple[int, str, str]] = []
        for iid in self._pop_rank:
            info = self.catalog.get(iid)
            if not info:
                continue
            gens = info.get("genres", "") or ""
            if gfilter and gfilter not in gens.lower():
                continue
            out.append((iid, self.title(iid), gens or (info.get("snippet") or "")[:80]))
            if len(out) >= limit:
                break
        return out

    def all_genres(self) -> List[str]:
        gens: set = set()
        for info in self.catalog.values():
            raw = info.get("genres") or ""
            for g in raw.replace("/", "|").split("|"):
                g = g.strip()
                if g and g.lower() != "(no genres listed)":
                    gens.add(g)
        return sorted(gens)

    def recommend_for_user(
        self, user_id: int, top_k: int = 10, with_explanation: bool = True
    ) -> List[Dict[str, Any]]:
        if with_explanation:
            raw = self.model.recommend_with_explanations(user_id, top_k=top_k)
        else:
            raw = [
                {"item_id": i, "score": s, "explanation": ""}
                for i, s in self.model.recommend(user_id, top_k=top_k)
            ]
        return [self._enrich(row) for row in raw]

    def recommend_cold_start(
        self, seed_item_ids: List[int], top_k: int = 10
    ) -> List[Dict[str, Any]]:
        cold = ColdStartRecommender(
            n_users=self.model.n_users,
            n_items=self.model.n_items,
            use_semantic=True,
            use_rag=False,
            device=self.device,
            encoder_name=config.LLM_ENCODER_NAME,
        )
        cold.semantic_bridge = self.model.semantic_bridge
        cold.item_metadata = self.model.item_metadata
        cold.item_texts = self.model.item_texts
        cold.cf_model = self.model.cf_model
        recs = cold.recommend_for_new_user(
            seed_item_ids, top_k=top_k, item_type=self.item_type
        )
        label = "sách" if self.domain == "book" else "phim"
        return [
            self._enrich(
                {
                    "item_id": i,
                    "score": s,
                    "explanation": (
                        f"Gợi ý {label} gần về nội dung với lựa chọn của bạn "
                        f"(độ tương đồng {s:.3f})."
                    ),
                }
            )
            for i, s in recs
        ]

    def _enrich(self, row: Dict[str, Any]) -> Dict[str, Any]:
        iid = int(row["item_id"])
        return {
            **row,
            "title": self.title(iid),
            "genres": self.genres(iid),
            "snippet": self.snippet(iid),
            "external_id": self.external_id(iid),
            "is_cold": iid in self.cold_items,
            "domain": self.domain,
        }

    def cross_domain_books_to_movies(
        self, book_descriptions: List[str], top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """Free-text book prefs → movies (engine must be movie domain)."""
        bridge = self.model.semantic_bridge
        if bridge is None:
            return []
        ids = list(range(10_000, 10_000 + len(book_descriptions)))
        bridge.encode_items_batch(ids, book_descriptions, "book", batch_size=8)
        recs = bridge.recommend_cross_domain(ids, "book", top_k=top_k)
        return [self._enrich({"item_id": mid, "score": sc, "explanation": ""}) for mid, sc in recs]

    def cross_domain_movies_to_books_text(
        self, movie_descriptions: List[str], top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """Free-text movie prefs → books (engine must be book domain)."""
        bridge = self.model.semantic_bridge
        if bridge is None:
            return []
        ids = list(range(20_000, 20_000 + len(movie_descriptions)))
        bridge.encode_items_batch(ids, movie_descriptions, "movie", batch_size=8)
        recs = bridge.recommend_cross_domain(ids, "movie", top_k=top_k)
        return [
            self._enrich(
                {
                    "item_id": bid,
                    "score": sc,
                    "explanation": "Cầu nối ngữ nghĩa từ mô tả phim → sách.",
                }
            )
            for bid, sc in recs
        ]
