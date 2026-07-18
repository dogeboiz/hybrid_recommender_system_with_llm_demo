"""
Collaborative Filtering backbones: Matrix Factorization and LightGCN,
with optional gated semantic fusion: q' = q + sigmoid(alpha) * W e.
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MatrixFactorization(nn.Module):
    """Biased MF with optional gated semantic fusion into item vectors."""

    def __init__(
        self,
        n_users: int,
        n_items: int,
        embedding_dim: int = 64,
        semantic_dim: int = 384,
        use_semantic: bool = False,
        gate_mode: str = "learnable",
    ):
        super().__init__()
        self.n_users = n_users
        self.n_items = n_items
        self.embedding_dim = embedding_dim
        self.use_semantic = use_semantic
        # learnable | fixed (gate=1) | none (alias of fixed ungated add)
        self.gate_mode = gate_mode if use_semantic else "none"

        self.user_embedding = nn.Embedding(n_users, embedding_dim)
        self.item_embedding = nn.Embedding(n_items, embedding_dim)
        self.user_bias = nn.Embedding(n_users, 1)
        self.item_bias = nn.Embedding(n_items, 1)

        nn.init.normal_(self.user_embedding.weight, std=0.01)
        nn.init.normal_(self.item_embedding.weight, std=0.01)
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.item_bias.weight)

        self.semantic_proj: Optional[nn.Linear] = None
        self.register_buffer(
            "item_semantic",
            torch.zeros(n_items, semantic_dim),
            persistent=True,
        )
        if use_semantic:
            self.semantic_proj = nn.Linear(semantic_dim, embedding_dim, bias=False)
            nn.init.xavier_uniform_(self.semantic_proj.weight)
            self.semantic_proj.weight.data.mul_(0.1)
            if self.gate_mode == "learnable":
                self.semantic_gate = nn.Parameter(torch.tensor(-1.5))
            else:
                # Ungated / fixed: q' = q + W e  (equivalent to gate=1)
                self.register_buffer("semantic_gate", torch.tensor(10.0))

    def set_item_semantic(self, embeddings: torch.Tensor) -> None:
        """Freeze encoder outputs into buffer [n_items, semantic_dim]."""
        if embeddings.shape[0] != self.n_items:
            raise ValueError("semantic embeddings must cover all items")
        self.item_semantic.copy_(embeddings.detach().float())

    def fusion_gate_value(self) -> float:
        if not self.use_semantic:
            return 0.0
        return float(torch.sigmoid(self.semantic_gate).detach())

    def item_vectors(self) -> torch.Tensor:
        q = self.item_embedding.weight
        if self.use_semantic and self.semantic_proj is not None:
            gate = torch.sigmoid(self.semantic_gate)
            return q + gate * self.semantic_proj(self.item_semantic)
        return q

    def forward(
        self,
        user_ids: torch.Tensor,
        item_ids: torch.Tensor,
    ) -> torch.Tensor:
        u = self.user_embedding(user_ids)
        q = self.item_vectors()[item_ids]
        score = (u * q).sum(dim=-1)
        score = score + self.user_bias(user_ids).squeeze(-1)
        score = score + self.item_bias(item_ids).squeeze(-1)
        return score

    def score_all(self, user_ids: torch.Tensor) -> torch.Tensor:
        """Return [batch, n_items] scores."""
        u = self.user_embedding(user_ids)  # [B, D]
        q = self.item_vectors()  # [N, D]
        scores = u @ q.T
        scores = scores + self.user_bias(user_ids)
        scores = scores + self.item_bias.weight.T
        return scores


class LightGCN(nn.Module):
    """
    LightGCN with optional semantic injection at layer-0 item embeddings:
        E_item^(0) = E_ID + proj(E_LLM)
    """

    def __init__(
        self,
        n_users: int,
        n_items: int,
        embedding_dim: int = 64,
        n_layers: int = 3,
        semantic_dim: int = 384,
        use_semantic: bool = False,
        gate_mode: str = "learnable",
    ):
        super().__init__()
        self.n_users = n_users
        self.n_items = n_items
        self.embedding_dim = embedding_dim
        self.n_layers = n_layers
        self.use_semantic = use_semantic
        self.gate_mode = gate_mode if use_semantic else "none"

        self.user_embedding = nn.Embedding(n_users, embedding_dim)
        self.item_embedding = nn.Embedding(n_items, embedding_dim)
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)

        self.semantic_proj: Optional[nn.Linear] = None
        self.register_buffer(
            "item_semantic",
            torch.zeros(n_items, semantic_dim),
            persistent=True,
        )
        # True nếu item có ít nhất 1 cạnh train (warm); False = isolated / cold
        self.register_buffer(
            "item_has_edge",
            torch.ones(n_items, dtype=torch.bool),
            persistent=True,
        )
        if use_semantic:
            self.semantic_proj = nn.Linear(semantic_dim, embedding_dim, bias=False)
            nn.init.xavier_uniform_(self.semantic_proj.weight)
            self.semantic_proj.weight.data.mul_(0.1)
            if self.gate_mode == "learnable":
                self.semantic_gate = nn.Parameter(torch.tensor(-1.5))
            else:
                self.register_buffer("semantic_gate", torch.tensor(10.0))

        self._cached_adj: Optional[torch.Tensor] = None

    def set_item_semantic(self, embeddings: torch.Tensor) -> None:
        if embeddings.shape[0] != self.n_items:
            raise ValueError("semantic embeddings must cover all items")
        self.item_semantic.copy_(embeddings.detach().float())

    def fusion_gate_value(self) -> float:
        if not self.use_semantic:
            return 0.0
        return float(torch.sigmoid(self.semantic_gate).detach())

    def set_adj_matrix(self, adj: torch.Tensor) -> None:
        """Normalized sparse/dense adjacency of size (n_users+n_items)^2."""
        self._cached_adj = adj
        # Mark items that appear in the graph (have train interactions)
        if adj.is_sparse:
            idx = adj.coalesce().indices()
            item_nodes = idx[0, idx[0] >= self.n_users] - self.n_users
            has = torch.zeros(self.n_items, dtype=torch.bool, device=adj.device)
            if item_nodes.numel() > 0:
                has[item_nodes.unique()] = True
            self.item_has_edge.copy_(has)
        else:
            deg = adj[self.n_users :, :].sum(dim=1)
            self.item_has_edge.copy_(deg > 0)

    def _ego_embeddings(self) -> torch.Tensor:
        item_e = self.item_embedding.weight
        if self.use_semantic and self.semantic_proj is not None:
            gate = torch.sigmoid(self.semantic_gate)
            item_e = item_e + gate * self.semantic_proj(self.item_semantic)
        return torch.cat([self.user_embedding.weight, item_e], dim=0)

    def propagate(self, adj: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        adj = adj if adj is not None else self._cached_adj
        if adj is None:
            raise RuntimeError("Adjacency matrix not set. Call set_adj_matrix().")

        ego = self._ego_embeddings()
        all_emb = ego
        embs = [all_emb]
        for _ in range(self.n_layers):
            if adj.is_sparse:
                all_emb = torch.sparse.mm(adj, all_emb)
            else:
                all_emb = adj @ all_emb
            embs.append(all_emb)
        out = torch.stack(embs, dim=0).mean(dim=0)
        user_e = out[: self.n_users]
        item_e = out[self.n_users :]
        # Cold / isolated items: giữ ego (ID + semantic), tránh bị pha loãng về 0
        item_ego = ego[self.n_users :]
        mask = self.item_has_edge.unsqueeze(1)
        item_e = torch.where(mask, item_e, item_ego)
        return user_e, item_e

    def forward(
        self,
        user_ids: torch.Tensor,
        item_ids: torch.Tensor,
        adj: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        user_e, item_e = self.propagate(adj)
        return (user_e[user_ids] * item_e[item_ids]).sum(dim=-1)

    def score_all(
        self,
        user_ids: torch.Tensor,
        adj: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        user_e, item_e = self.propagate(adj)
        return user_e[user_ids] @ item_e.T


def bpr_loss(
    pos_scores: torch.Tensor,
    neg_scores: torch.Tensor,
) -> torch.Tensor:
    """Bayesian Personalized Ranking loss."""
    return -F.logsigmoid(pos_scores - neg_scores).mean()


def build_normalized_adj(
    n_users: int,
    n_items: int,
    user_ids: torch.Tensor,
    item_ids: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """
    Build symmetric normalized adjacency for LightGCN (sparse COO).
    Nodes: [0..n_users) users, [n_users..n_users+n_items) items.
    """
    n = n_users + n_items
    u = user_ids.long()
    i = item_ids.long() + n_users
    row = torch.cat([u, i])
    col = torch.cat([i, u])
    indices = torch.stack([row, col], dim=0)
    values = torch.ones(indices.shape[1], device=device)

    deg = torch.zeros(n, device=device)
    deg.index_add_(0, row, torch.ones_like(values))
    deg_inv_sqrt = deg.clamp(min=1.0).pow(-0.5)
    norm_values = deg_inv_sqrt[row] * values * deg_inv_sqrt[col]

    adj = torch.sparse_coo_tensor(indices, norm_values, (n, n), device=device)
    return adj.coalesce()
