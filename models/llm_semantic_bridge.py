"""
Semantic bridge: encode book/movie metadata with a shared SentenceTransformer
and support same-domain + cross-domain retrieval.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.metrics.pairwise import cosine_similarity


class LLMSemanticBridge:
    """
    Shared semantic space for books and movies.
    Encoder is frozen after precompute (stable for thesis experiments).
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "cpu",
        lazy_load: bool = True,
    ):
        self.model_name = model_name
        self.device = device
        self._model = None
        self.lazy_load = lazy_load
        self.embedding_dim = 384

        self.book_embeddings: Dict[int, np.ndarray] = {}
        self.movie_embeddings: Dict[int, np.ndarray] = {}
        self.embeddings_metadata: Dict[str, str] = {}

        if not lazy_load:
            self._ensure_model()

    def _ensure_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            try:
                from utils.hf_auth import load_hf_token

                load_hf_token()
            except Exception:
                pass
            self._model = SentenceTransformer(self.model_name, device=self.device)
            if hasattr(self._model, "get_embedding_dimension"):
                self.embedding_dim = self._model.get_embedding_dimension()
            else:
                self.embedding_dim = self._model.get_sentence_embedding_dimension()
        return self._model

    def encode_metadata(self, texts: List[str], batch_size: int = 64) -> np.ndarray:
        model = self._ensure_model()
        return model.encode(
            texts,
            convert_to_numpy=True,
            batch_size=batch_size,
            show_progress_bar=len(texts) > 200,
            normalize_embeddings=True,
        )

    def process_book_metadata(
        self,
        book_id: int,
        description: str,
        reviews: Optional[List[str]] = None,
    ) -> np.ndarray:
        text = description
        if reviews:
            text = f"{description} " + " ".join(reviews[:3])
        emb = self.encode_metadata([text])[0]
        self.book_embeddings[book_id] = emb
        self.embeddings_metadata[f"book_{book_id}"] = text
        return emb

    def process_movie_metadata(
        self,
        movie_id: int,
        description: str,
        reviews: Optional[List[str]] = None,
    ) -> np.ndarray:
        text = description
        if reviews:
            text = f"{description} " + " ".join(reviews[:3])
        emb = self.encode_metadata([text])[0]
        self.movie_embeddings[movie_id] = emb
        self.embeddings_metadata[f"movie_{movie_id}"] = text
        return emb

    def encode_items_batch(
        self,
        item_ids: List[int],
        texts: List[str],
        item_type: str,
        batch_size: int = 64,
    ) -> np.ndarray:
        embs = self.encode_metadata(texts, batch_size=batch_size)
        store = self.book_embeddings if item_type == "book" else self.movie_embeddings
        for i, item_id in enumerate(item_ids):
            store[item_id] = embs[i]
            self.embeddings_metadata[f"{item_type}_{item_id}"] = texts[i]
        return embs

    def build_item_matrix(
        self,
        n_items: int,
        item_type: str,
        fill_missing: bool = True,
    ) -> torch.Tensor:
        """Dense [n_items, dim] tensor aligned to mapped item ids."""
        store = self.book_embeddings if item_type == "book" else self.movie_embeddings
        dim = self.embedding_dim
        mat = np.zeros((n_items, dim), dtype=np.float32)
        for iid, emb in store.items():
            if 0 <= iid < n_items:
                mat[iid] = emb
                dim = emb.shape[0]
        if fill_missing:
            # zero vectors remain for items without text (cold / missing metadata)
            pass
        self.embedding_dim = dim
        return torch.from_numpy(mat)

    def find_semantic_similar_items(
        self,
        item_id: int,
        item_type: str,
        top_k: int = 10,
        cross_domain: bool = False,
    ) -> List[Tuple[int, float]]:
        if item_type == "book":
            if item_id not in self.book_embeddings:
                return []
            query = self.book_embeddings[item_id]
            if cross_domain:
                target = self.movie_embeddings
            else:
                target = {k: v for k, v in self.book_embeddings.items() if k != item_id}
        else:
            if item_id not in self.movie_embeddings:
                return []
            query = self.movie_embeddings[item_id]
            if cross_domain:
                target = self.book_embeddings
            else:
                target = {k: v for k, v in self.movie_embeddings.items() if k != item_id}

        if not target:
            return []
        ids, embs = zip(*target.items())
        sims = cosine_similarity([query], list(embs))[0]
        top_idx = np.argsort(sims)[-top_k:][::-1]
        return [(ids[i], float(sims[i])) for i in top_idx]

    def cross_domain_similarity(self, book_id: int, movie_id: int) -> float:
        if book_id not in self.book_embeddings or movie_id not in self.movie_embeddings:
            return 0.0
        sim = cosine_similarity(
            [self.book_embeddings[book_id]],
            [self.movie_embeddings[movie_id]],
        )[0][0]
        return float(sim)

    def recommend_cross_domain(
        self,
        source_item_ids: List[int],
        source_type: str,
        top_k: int = 10,
    ) -> List[Tuple[int, float]]:
        """
        Aggregate semantic neighbors in the other domain from a list of liked items.
        source_type: 'book' -> recommend movies; 'movie' -> recommend books.
        """
        scores: Dict[int, List[float]] = {}
        for sid in source_item_ids:
            neighbors = self.find_semantic_similar_items(
                sid, source_type, top_k=top_k * 3, cross_domain=True
            )
            for tid, sim in neighbors:
                scores.setdefault(tid, []).append(sim)
        ranked = [(i, float(np.mean(v))) for i, v in scores.items()]
        ranked.sort(key=lambda x: x[1], reverse=True)
        return ranked[:top_k]

    def user_profile_embedding(
        self,
        item_ids: List[int],
        item_type: str,
    ) -> Optional[np.ndarray]:
        store = self.book_embeddings if item_type == "book" else self.movie_embeddings
        vecs = [store[i] for i in item_ids if i in store]
        if not vecs:
            return None
        return np.mean(np.stack(vecs), axis=0)

    def retrieve_by_profile(
        self,
        profile: np.ndarray,
        target_type: str,
        top_k: int = 10,
        exclude: Optional[set] = None,
        candidate_ids: Optional[List[int]] = None,
    ) -> List[Tuple[int, float]]:
        store = self.book_embeddings if target_type == "book" else self.movie_embeddings
        exclude = exclude or set()
        cand_set = set(candidate_ids) if candidate_ids is not None else None
        items = [
            (i, e)
            for i, e in store.items()
            if i not in exclude and (cand_set is None or i in cand_set)
        ]
        if not items:
            return []
        ids, embs = zip(*items)
        sims = cosine_similarity([profile], list(embs))[0]
        k = min(top_k, len(ids))
        top_idx = np.argsort(sims)[-k:][::-1]
        return [(ids[i], float(sims[i])) for i in top_idx]
