"""
SASRec: Self-Attentive Sequential Recommendation (Kang & McAuley, ICDM 2018).
Lightweight implementation for warm ranking baseline comparison.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class PointWiseFeedForward(nn.Module):
    def __init__(self, hidden: int, dropout: float):
        super().__init__()
        self.conv1 = nn.Conv1d(hidden, hidden, kernel_size=1)
        self.dropout1 = nn.Dropout(dropout)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=1)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, H] -> conv wants [B, H, L]
        y = x.transpose(1, 2)
        y = self.dropout2(self.conv2(self.relu(self.dropout1(self.conv1(y)))))
        y = y.transpose(1, 2)
        return x + y


class SASRec(nn.Module):
    def __init__(
        self,
        n_items: int,
        hidden: int = 64,
        n_layers: int = 2,
        n_heads: int = 2,
        max_len: int = 50,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.n_items = n_items
        self.hidden = hidden
        self.max_len = max_len

        self.item_emb = nn.Embedding(n_items + 1, hidden, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, hidden)
        self.emb_dropout = nn.Dropout(dropout)

        self.attention_layers = nn.ModuleList()
        self.forward_layers = nn.ModuleList()
        self.attn_norms = nn.ModuleList()
        self.ffn_norms = nn.ModuleList()
        for _ in range(n_layers):
            self.attn_norms.append(nn.LayerNorm(hidden, eps=1e-8))
            self.attention_layers.append(
                nn.MultiheadAttention(hidden, n_heads, dropout=dropout, batch_first=True)
            )
            self.ffn_norms.append(nn.LayerNorm(hidden, eps=1e-8))
            self.forward_layers.append(PointWiseFeedForward(hidden, dropout))
        self.final_norm = nn.LayerNorm(hidden, eps=1e-8)
        nn.init.normal_(self.item_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        with torch.no_grad():
            self.item_emb.weight[0].zero_()

    def _causal_mask(self, L: int, device) -> torch.Tensor:
        # True = masked (ignored) for nn.MultiheadAttention
        return torch.triu(torch.ones(L, L, dtype=torch.bool, device=device), diagonal=1)

    def encode(self, seq: torch.Tensor) -> torch.Tensor:
        """
        seq: [B, L] item ids with 0 pad, 1..n_items are real items (shifted by +1).
        returns: [B, L, H]
        """
        B, L = seq.shape
        device = seq.device
        pos = torch.arange(L, device=device).unsqueeze(0).expand(B, -1)
        x = self.item_emb(seq) + self.pos_emb(pos)
        x = self.emb_dropout(x)
        pad_mask = seq == 0  # True for pads
        attn_mask = self._causal_mask(L, device)
        for attn_norm, attn, ffn_norm, ffn in zip(
            self.attn_norms, self.attention_layers, self.ffn_norms, self.forward_layers
        ):
            q = attn_norm(x)
            y, _ = attn(
                q, q, q, attn_mask=attn_mask, key_padding_mask=pad_mask, need_weights=False
            )
            x = x + y
            x = ffn(ffn_norm(x))
        return self.final_norm(x)

    def forward_logits(self, seq: torch.Tensor) -> torch.Tensor:
        """Return logits over items (excluding pad index 0): [B, L, n_items]."""
        h = self.encode(seq)  # [B, L, H]
        # Compare to item embeddings 1..n_items
        w = self.item_emb.weight[1:]  # [n_items, H]
        return h @ w.T


class SASRecRecommender:
    """Wrapper with recommend() compatible with RecommenderEvaluator."""

    def __init__(
        self,
        model: SASRec,
        user_sequences: Dict[int, List[int]],
        device: str = "cpu",
        max_len: int = 50,
    ):
        self.model = model.to(device)
        self.model.eval()
        self.user_sequences = user_sequences
        self.device = device
        self.max_len = max_len
        self.user_item_history = {u: list(seq) for u, seq in user_sequences.items()}
        self.n_items = model.n_items

    def _pack_seq(self, items: List[int]) -> torch.Tensor:
        # store raw item ids 0..n_items-1; embedding uses +1
        seq = items[-self.max_len :]
        padded = [0] * (self.max_len - len(seq)) + [i + 1 for i in seq]
        return torch.tensor([padded], dtype=torch.long, device=self.device)

    @torch.no_grad()
    def recommend(
        self,
        user_id: int,
        top_k: int = 10,
        item_filter: Optional[List[int]] = None,
    ) -> List[Tuple[int, float]]:
        hist = self.user_sequences.get(user_id, [])
        if not hist:
            # cold user: popularity-agnostic zeros
            scores = torch.zeros(self.n_items, device=self.device)
        else:
            seq = self._pack_seq(hist)
            h = self.model.encode(seq)[0, -1]  # last position
            w = self.model.item_emb.weight[1:]
            scores = h @ w.T
            # mask training history
            scores[hist] = -1e9

        if item_filter is not None:
            mask = torch.full_like(scores, -1e9)
            idx = torch.tensor(item_filter, dtype=torch.long, device=self.device)
            mask[idx] = scores[idx]
            scores = mask

        k = min(top_k, scores.numel())
        vals, inds = torch.topk(scores, k)
        return [(int(i), float(v)) for i, v in zip(inds.tolist(), vals.tolist())]
