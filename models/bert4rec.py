"""
BERT4Rec: Bidirectional Transformer for sequential recommendation
(Sun et al., CIKM 2019) — Cloze / masked-item training.

Token layout (embedding index):
  0          : [PAD]
  1          : [MASK]
  2 .. N+1   : items 0 .. N-1   (raw item id + 2)
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn


class PointWiseFeedForward(nn.Module):
    def __init__(self, hidden: int, dropout: float):
        super().__init__()
        self.conv1 = nn.Conv1d(hidden, hidden, kernel_size=1)
        self.dropout1 = nn.Dropout(dropout)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=1)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.transpose(1, 2)
        y = self.dropout2(self.conv2(self.relu(self.dropout1(self.conv1(y)))))
        y = y.transpose(1, 2)
        return x + y


class BERT4Rec(nn.Module):
    PAD_ID = 0
    MASK_ID = 1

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
        # vocab: pad + mask + items
        self.vocab_size = n_items + 2

        self.item_emb = nn.Embedding(self.vocab_size, hidden, padding_idx=self.PAD_ID)
        self.pos_emb = nn.Embedding(max_len, hidden)
        self.emb_dropout = nn.Dropout(dropout)

        self.attn_norms = nn.ModuleList()
        self.attention_layers = nn.ModuleList()
        self.ffn_norms = nn.ModuleList()
        self.forward_layers = nn.ModuleList()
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
            self.item_emb.weight[self.PAD_ID].zero_()

    @staticmethod
    def item_to_token(item_ids: torch.Tensor) -> torch.Tensor:
        """raw item id (0..n_items-1) -> embedding token (>=2)."""
        return item_ids + 2

    def encode(self, seq: torch.Tensor) -> torch.Tensor:
        """
        Bidirectional encode.
        seq: [B, L] token ids (0=pad, 1=mask, >=2=item).
        returns: [B, L, H]
        """
        B, L = seq.shape
        device = seq.device
        pos = torch.arange(L, device=device).unsqueeze(0).expand(B, -1)
        x = self.item_emb(seq) + self.pos_emb(pos)
        x = self.emb_dropout(x)
        pad_mask = seq == self.PAD_ID
        for attn_norm, attn, ffn_norm, ffn in zip(
            self.attn_norms, self.attention_layers, self.ffn_norms, self.forward_layers
        ):
            q = attn_norm(x)
            # No causal mask — full bidirectional attention (BERT4Rec).
            y, _ = attn(q, q, q, key_padding_mask=pad_mask, need_weights=False)
            x = x + y
            x = ffn(ffn_norm(x))
        return self.final_norm(x)

    def item_weight_matrix(self) -> torch.Tensor:
        """Tied item embeddings for scoring: [n_items, H] (excludes pad/mask)."""
        return self.item_emb.weight[2:]

    def scores_at_positions(self, h: torch.Tensor) -> torch.Tensor:
        """
        h: [B, H] or [B, L, H] -> logits over items [..., n_items].
        """
        w = self.item_weight_matrix()
        return h @ w.T


class BERT4RecRecommender:
    """recommend() compatible with RecommenderEvaluator (same protocol as SASRec)."""

    def __init__(
        self,
        model: BERT4Rec,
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

    def _pack_for_next_item(self, items: List[int]) -> torch.Tensor:
        """
        Next-item Cloze inference: last max_len-1 history items + [MASK] at the end.
        Left-pad with [PAD] to max_len.
        """
        hist = items[-(self.max_len - 1) :] if items else []
        tokens = [i + 2 for i in hist] + [BERT4Rec.MASK_ID]
        padded = [BERT4Rec.PAD_ID] * (self.max_len - len(tokens)) + tokens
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
            scores = torch.zeros(self.n_items, device=self.device)
        else:
            seq = self._pack_for_next_item(hist)
            h = self.model.encode(seq)[0, -1]  # representation at [MASK]
            scores = self.model.scores_at_positions(h)
            scores[hist] = -1e9

        if item_filter is not None:
            mask = torch.full_like(scores, -1e9)
            idx = torch.tensor(item_filter, dtype=torch.long, device=self.device)
            mask[idx] = scores[idx]
            scores = mask

        k = min(top_k, scores.numel())
        vals, inds = torch.topk(scores, k)
        return [(int(i), float(v)) for i, v in zip(inds.tolist(), vals.tolist())]
