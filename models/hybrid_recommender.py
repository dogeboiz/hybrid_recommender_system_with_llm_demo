"""
Hybrid recommender: MF / LightGCN + semantic fusion + RAG explanations.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

try:
    from torch.amp import GradScaler, autocast
except ImportError:  # PyTorch < 2.0
    from torch.cuda.amp import GradScaler, autocast

from models.llm_semantic_bridge import LLMSemanticBridge
from models.matrix_factorization import (
    LightGCN,
    MatrixFactorization,
    bpr_loss,
    build_normalized_adj,
)
from rag.explanation_generator import ExplanationGenerator, SimpleExplanationGenerator


class BPRDataset(Dataset):
    def __init__(
        self,
        users: np.ndarray,
        pos_items: np.ndarray,
        n_items: int,
        user_pos: Dict[int, set],
        n_neg: int = 1,
    ):
        self.users = users.astype(np.int64)
        self.pos_items = pos_items.astype(np.int64)
        self.n_items = n_items
        self.user_pos = user_pos
        self.n_neg = max(1, int(n_neg))

    def __len__(self):
        return len(self.users)

    def __getitem__(self, idx):
        u = int(self.users[idx])
        pos = int(self.pos_items[idx])
        pos_set = self.user_pos.get(u, set())
        negs = []
        while len(negs) < self.n_neg:
            j = np.random.randint(0, self.n_items)
            if j not in pos_set:
                negs.append(j)
        if self.n_neg == 1:
            return u, pos, negs[0]
        return u, pos, np.array(negs, dtype=np.int64)


class HybridRecommender:
    """
    Backbone in {'mf', 'lightgcn'} with optional semantic fusion.
    Training uses batched BPR (+ AMP on CUDA).
    """

    def __init__(
        self,
        n_users: int,
        n_items: int,
        cf_embedding_dim: int = 64,
        backbone: str = "mf",
        use_semantic: bool = True,
        use_rag: bool = True,
        n_layers: int = 3,
        semantic_dim: int = 384,
        encoder_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "cpu",
        use_amp: bool = False,
        gate_mode: str = "learnable",
        use_rag_generator: Optional[bool] = None,
        explanation_model: Optional[str] = None,
        rag_top_k: int = 5,
    ):
        self.device = device
        self.n_users = n_users
        self.n_items = n_items
        self.backbone = backbone
        self.use_semantic = use_semantic
        self.use_rag = use_rag
        self.gate_mode = gate_mode if use_semantic else "none"
        # LightGCN uses torch.sparse.mm which does not support fp16/Half on CUDA
        self.use_amp = use_amp and device.startswith("cuda") and backbone != "lightgcn"
        self.item_type_default = "movie"

        if backbone == "lightgcn":
            self.cf_model: nn.Module = LightGCN(
                n_users,
                n_items,
                embedding_dim=cf_embedding_dim,
                n_layers=n_layers,
                semantic_dim=semantic_dim,
                use_semantic=use_semantic,
                gate_mode=self.gate_mode,
            ).to(device)
        else:
            self.cf_model = MatrixFactorization(
                n_users,
                n_items,
                embedding_dim=cf_embedding_dim,
                semantic_dim=semantic_dim,
                use_semantic=use_semantic,
                gate_mode=self.gate_mode,
            ).to(device)

        self.semantic_bridge = LLMSemanticBridge(
            model_name=encoder_name, device=device, lazy_load=True
        ) if use_semantic else None

        if use_rag:
            import config as _cfg

            gen_flag = (
                _cfg.USE_RAG_GENERATOR
                if use_rag_generator is None
                else use_rag_generator
            )
            gen_name = explanation_model or getattr(_cfg, "EXPLANATION_MODEL", "gpt2")
            self.explanation_gen = ExplanationGenerator(
                device=device,
                encoder_name=encoder_name,
                generator_name=gen_name,
                use_generator=bool(gen_flag),
                rag_top_k=rag_top_k or getattr(_cfg, "RAG_TOP_K", 5),
                max_new_tokens=getattr(_cfg, "RAG_MAX_NEW_TOKENS", 80),
            )
        else:
            self.explanation_gen = SimpleExplanationGenerator()

        self.user_item_history: Dict[int, set] = {}
        self.item_metadata: Dict[int, Dict] = {}
        self.item_texts: Dict[int, str] = {}

    def add_user_item_interaction(self, user_id: int, item_id: int, rating: float = 1.0):
        self.user_item_history.setdefault(user_id, set()).add(item_id)

    def add_item_metadata(
        self,
        item_id: int,
        description: str,
        item_type: str = "movie",
        reviews: Optional[List[str]] = None,
    ):
        self.item_metadata[item_id] = {
            "description": description,
            "type": item_type,
            "reviews": reviews or [],
        }
        text = description
        if reviews:
            text = f"{description} " + " ".join(reviews[:2])
        self.item_texts[item_id] = text
        if self.use_rag:
            self.explanation_gen.add_item_context(item_id, text, item_type)

    def build_semantic_features(self, item_type: str = "movie", batch_size: int = 64):
        if not self.use_semantic or self.semantic_bridge is None:
            return
        ids = sorted(self.item_texts.keys())
        texts = [self.item_texts[i] for i in ids]
        if not ids:
            return
        self.semantic_bridge.encode_items_batch(ids, texts, item_type, batch_size=batch_size)
        mat = self.semantic_bridge.build_item_matrix(self.n_items, item_type)
        self.cf_model.set_item_semantic(mat.to(self.device))
        self.item_type_default = item_type

    def build_graph(self, train_users: np.ndarray, train_items: np.ndarray):
        if self.backbone != "lightgcn":
            return
        adj = build_normalized_adj(
            self.n_users,
            self.n_items,
            torch.as_tensor(train_users, device=self.device),
            torch.as_tensor(train_items, device=self.device),
            device=torch.device(self.device),
        )
        self.cf_model.set_adj_matrix(adj)

    def train_bpr(
        self,
        train_users: np.ndarray,
        train_items: np.ndarray,
        epochs: int = 50,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 4096,
        num_workers: int = 0,
        pin_memory: bool = False,
        patience: int = 8,
        n_neg: int = 1,
    ) -> List[float]:
        for u, i in zip(train_users, train_items):
            self.add_user_item_interaction(int(u), int(i))

        user_pos: Dict[int, set] = {}
        for u, i in zip(train_users, train_items):
            user_pos.setdefault(int(u), set()).add(int(i))

        self.build_graph(train_users, train_items)

        dataset = BPRDataset(
            train_users, train_items, self.n_items, user_pos, n_neg=n_neg
        )
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
        )

        optimizer = torch.optim.Adam(
            self.cf_model.parameters(), lr=lr, weight_decay=weight_decay
        )
        amp_device = "cuda" if str(self.device).startswith("cuda") else "cpu"
        try:
            scaler = GradScaler(amp_device, enabled=self.use_amp)
        except TypeError:
            scaler = GradScaler(enabled=self.use_amp)
        losses: List[float] = []
        best = float("inf")
        stall = 0

        self.cf_model.train()
        for epoch in range(epochs):
            total = 0.0
            n = 0
            for batch in loader:
                users, pos, neg = batch
                users = users.to(self.device, non_blocking=True)
                pos = pos.to(self.device, non_blocking=True)
                neg = neg.to(self.device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                try:
                    amp_ctx = autocast(amp_device, enabled=self.use_amp)
                except TypeError:
                    amp_ctx = autocast(enabled=self.use_amp)
                with amp_ctx:
                    pos_s = self.cf_model(users, pos)
                    if neg.ndim == 1:
                        neg_s = self.cf_model(users, neg)
                        loss = bpr_loss(pos_s, neg_s)
                    else:
                        # neg: [B, K]
                        bsz, k = neg.shape
                        users_e = users.unsqueeze(1).expand(-1, k).reshape(-1)
                        neg_flat = neg.reshape(-1)
                        neg_s = self.cf_model(users_e, neg_flat).view(bsz, k)
                        loss = -F.logsigmoid(pos_s.unsqueeze(1) - neg_s).mean()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                total += loss.item() * len(users)
                n += len(users)
            avg = total / max(n, 1)
            losses.append(avg)
            if (epoch + 1) % 5 == 0 or epoch == 0:
                gate = None
                if hasattr(self.cf_model, "semantic_gate"):
                    gate = float(torch.sigmoid(self.cf_model.semantic_gate).detach())
                extra = f"  gate={gate:.3f}" if gate is not None else ""
                print(f"Epoch {epoch+1}/{epochs}  BPR loss={avg:.4f}{extra}")
            if avg < best - 1e-4:
                best = avg
                stall = 0
            else:
                stall += 1
                if stall >= patience:
                    print(f"Early stop at epoch {epoch+1}")
                    break
        return losses

    @torch.no_grad()
    def recommend(
        self,
        user_id: int,
        top_k: int = 10,
        exclude_seen: bool = True,
        item_filter: Optional[List[int]] = None,
    ) -> List[Tuple[int, float]]:
        self.cf_model.eval()
        user_t = torch.tensor([user_id], device=self.device)
        scores = self.cf_model.score_all(user_t).squeeze(0).detach().cpu().numpy()
        if exclude_seen:
            for seen in self.user_item_history.get(user_id, set()):
                if 0 <= seen < len(scores):
                    scores[seen] = -1e9
        if item_filter is not None:
            mask = np.full_like(scores, -1e9)
            for i in item_filter:
                if 0 <= i < len(scores):
                    mask[i] = scores[i]
            scores = mask
        top_idx = np.argpartition(-scores, min(top_k, len(scores) - 1))[:top_k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        return [(int(i), float(scores[i])) for i in top_idx]

    def explain(self, user_id: int, item_id: int, score: float) -> str:
        liked = [
            self.item_texts.get(i, "")
            for i in list(self.user_item_history.get(user_id, []))[:5]
        ]
        item_type = self.item_metadata.get(item_id, {}).get("type", self.item_type_default)
        out = self.explanation_gen.generate_explanation(
            user_id, item_id, score, item_type=item_type, liked_summaries=liked
        )
        if isinstance(out, dict):
            return out.get("explanation", str(out))
        return str(out)

    def recommend_with_explanations(self, user_id: int, top_k: int = 10) -> List[Dict]:
        if self.use_rag and hasattr(self.explanation_gen, "build_index"):
            if getattr(self.explanation_gen, "_index", None) is None:
                self.explanation_gen.build_index()
        recs = self.recommend(user_id, top_k=top_k)
        results = []
        liked = [
            self.item_texts.get(i, "")
            for i in list(self.user_item_history.get(user_id, []))[:5]
        ]
        for item_id, score in recs:
            item_type = self.item_metadata.get(item_id, {}).get("type", self.item_type_default)
            expl = self.explanation_gen.generate_explanation(
                user_id, item_id, score, item_type=item_type, liked_summaries=liked
            )
            if isinstance(expl, dict):
                results.append(
                    {
                        "item_id": item_id,
                        "score": score,
                        "explanation": expl.get("explanation", ""),
                        "evidence": expl.get("evidence", []),
                        "faithfulness": expl.get("faithfulness", 0.0),
                        "generation_mode": expl.get("generation_mode", "template"),
                    }
                )
            else:
                results.append({"item_id": item_id, "score": score, "explanation": expl})
        return results

    def recommend_cross_domain(
        self,
        source_item_ids: List[int],
        source_type: str,
        top_k: int = 10,
    ) -> List[Tuple[int, float]]:
        if not self.semantic_bridge:
            return []
        return self.semantic_bridge.recommend_cross_domain(
            source_item_ids, source_type, top_k=top_k
        )

    def save(self, path: str, extra: Optional[Dict] = None):
        payload = {
            "cf_model": self.cf_model.state_dict(),
            "backbone": self.backbone,
            "use_semantic": self.use_semantic,
            "gate_mode": getattr(self, "gate_mode", "learnable"),
            "n_users": self.n_users,
            "n_items": self.n_items,
            "user_item_history": {int(k): list(v) for k, v in self.user_item_history.items()},
            "item_metadata": self.item_metadata,
            "item_texts": self.item_texts,
            "item_type_default": self.item_type_default,
            "cf_embedding_dim": int(self.cf_model.embedding_dim)
            if hasattr(self.cf_model, "embedding_dim")
            else 64,
            "n_layers": int(getattr(self.cf_model, "n_layers", 3)),
        }
        if extra:
            payload.update(extra)
        torch.save(payload, path)

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.cf_model.load_state_dict(ckpt["cf_model"], strict=False)
        hist = ckpt.get("user_item_history", {})
        self.user_item_history = {int(k): set(v) for k, v in hist.items()}
        self.item_metadata = ckpt.get("item_metadata", {})
        self.item_texts = ckpt.get("item_texts", {})
        self.item_type_default = ckpt.get("item_type_default", "movie")
        # Rebuild graph for LightGCN from history if needed
        if self.backbone == "lightgcn" and self.user_item_history:
            users, items = [], []
            for u, iset in self.user_item_history.items():
                for i in iset:
                    users.append(u)
                    items.append(i)
            self.build_graph(np.array(users), np.array(items))
        return ckpt

    @classmethod
    def from_checkpoint(
        cls,
        path: str,
        device: str = "cpu",
        use_rag: bool = True,
        encoder_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> "HybridRecommender":
        ckpt = torch.load(path, map_location=device, weights_only=False)
        model = cls(
            n_users=int(ckpt["n_users"]),
            n_items=int(ckpt["n_items"]),
            cf_embedding_dim=int(ckpt.get("cf_embedding_dim", 64)),
            backbone=ckpt.get("backbone", "mf"),
            use_semantic=bool(ckpt.get("use_semantic", True)),
            use_rag=use_rag,
            n_layers=int(ckpt.get("n_layers", 3)),
            encoder_name=encoder_name,
            device=device,
            use_amp=False,
            gate_mode=ckpt.get("gate_mode", "learnable"),
        )
        model.load(path)
        if model.use_semantic and model.item_texts:
            model.build_semantic_features(
                item_type=model.item_type_default, batch_size=128
            )
        if use_rag:
            for iid, text in model.item_texts.items():
                model.explanation_gen.add_item_context(
                    iid, text, model.item_type_default
                )
            if hasattr(model.explanation_gen, "build_index"):
                try:
                    model.explanation_gen.build_index(batch_size=64)
                except Exception as e:
                    print(f"[warn] RAG index build skipped: {e}")
        return model


class ColdStartRecommender(HybridRecommender):
    def recommend_for_new_user(
        self,
        initial_items: List[int],
        top_k: int = 10,
        item_type: str = "movie",
    ) -> List[Tuple[int, float]]:
        if self.semantic_bridge is None:
            return self.recommend(0, top_k=top_k, exclude_seen=False)
        profile = self.semantic_bridge.user_profile_embedding(initial_items, item_type)
        if profile is None:
            return []
        return self.semantic_bridge.retrieve_by_profile(
            profile, item_type, top_k=top_k, exclude=set(initial_items)
        )


class SemanticOnlyRecommender:
    """Content / semantic-only baseline (no CF)."""

    def __init__(self, bridge: LLMSemanticBridge, item_type: str, user_history: Dict[int, set]):
        self.bridge = bridge
        self.item_type = item_type
        self.user_history = user_history

    def recommend(self, user_id: int, top_k: int = 10, **kwargs) -> List[Tuple[int, float]]:
        hist = list(self.user_history.get(user_id, []))
        profile = self.bridge.user_profile_embedding(hist, self.item_type)
        if profile is None:
            return []
        item_filter = kwargs.get("item_filter")
        return self.bridge.retrieve_by_profile(
            profile,
            self.item_type,
            top_k=top_k,
            exclude=set(hist),
            candidate_ids=item_filter,
        )
