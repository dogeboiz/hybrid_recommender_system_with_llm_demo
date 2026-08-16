"""
Train + evaluate SASRec on MovieLens (defense stronger sequential baseline).

Usage:
  python scripts/train_eval_sasrec.py --data_dir data/movielens --epochs 40
  python scripts/train_eval_sasrec.py --data_dir data/movielens_1m --tag movielens_1m --epochs 30
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
from data_processing.movie_data import MovieLensDataProcessor
from data_processing.splits import positive_pairs
from models.sasrec import SASRec, SASRecRecommender
from utils.evaluation import RecommenderEvaluator, print_metrics


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_user_sequences(
    train_u: np.ndarray,
    train_i: np.ndarray,
    train_df=None,
) -> Dict[int, List[int]]:
    """Chronological sequences when timestamps exist; else interaction order."""
    seqs: Dict[int, List[int]] = defaultdict(list)
    if train_df is not None and "timestamp" in train_df.columns:
        df = train_df.sort_values(["userId", "timestamp"])
        for u, i in zip(df["userId"].astype(int), df["itemId"].astype(int)):
            seqs[int(u)].append(int(i))
    else:
        for u, i in zip(train_u, train_i):
            seqs[int(u)].append(int(i))
    return dict(seqs)


class SASRecTrainDataset(Dataset):
    """Next-item training: input prefix → predict next; sample 1 negative."""

    def __init__(
        self,
        sequences: Dict[int, List[int]],
        n_items: int,
        max_len: int = 50,
    ):
        self.n_items = n_items
        self.max_len = max_len
        self.samples: List[Tuple[List[int], int, set]] = []
        for _u, items in sequences.items():
            if len(items) < 2:
                continue
            pos_set = set(items)
            for t in range(1, len(items)):
                hist = items[max(0, t - max_len) : t]
                target = items[t]
                self.samples.append((hist, target, pos_set))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        hist, target, pos_set = self.samples[idx]
        # pad left with 0; store item+1
        padded = [0] * (self.max_len - len(hist)) + [i + 1 for i in hist]
        neg = np.random.randint(0, self.n_items)
        while neg in pos_set:
            neg = np.random.randint(0, self.n_items)
        return (
            torch.tensor(padded, dtype=torch.long),
            torch.tensor(target, dtype=torch.long),
            torch.tensor(int(neg), dtype=torch.long),
        )


def train_sasrec(
    model: SASRec,
    loader: DataLoader,
    epochs: int,
    lr: float,
    device: str,
    patience: int = 8,
) -> List[float]:
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    model.train()
    losses: List[float] = []
    best = float("inf")
    bad = 0
    for ep in range(1, epochs + 1):
        total = 0.0
        n = 0
        for seq, pos, neg in tqdm(loader, desc=f"SASRec ep{ep}", leave=False):
            seq = seq.to(device)
            pos = pos.to(device)
            neg = neg.to(device)
            h = model.encode(seq)[:, -1, :]  # [B, H]
            pos_e = model.item_emb(pos + 1)
            neg_e = model.item_emb(neg + 1)
            pos_score = (h * pos_e).sum(-1)
            neg_score = (h * neg_e).sum(-1)
            loss = -F.logsigmoid(pos_score - neg_score).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.item())
            n += 1
        avg = total / max(n, 1)
        losses.append(avg)
        print(f"  epoch {ep}: loss={avg:.4f}")
        if avg < best - 1e-4:
            best = avg
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                print(f"  early stop at epoch {ep}")
                break
    return losses


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default=config.MOVIES_DIR)
    parser.add_argument("--tag", default="")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--max_len", type=int, default=50)
    parser.add_argument("--n_layers", type=int, default=2)
    parser.add_argument("--n_heads", type=int, default=2)
    parser.add_argument("--device", default=config.DEVICE)
    parser.add_argument("--eval_users", type=int, default=None)
    args = parser.parse_args()
    set_seed(config.SEED)
    if not args.tag:
        args.tag = Path(args.data_dir).name

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"

    processor = MovieLensDataProcessor(args.data_dir)
    processor.load_data()
    processor.preprocess(config.MIN_RATINGS_PER_USER, config.MIN_RATINGS_PER_ITEM)
    train_df, test_df = processor.get_train_test_split(
        test_ratio=config.TEST_RATIO,
        leave_one_out=config.LEAVE_ONE_OUT,
        cold_start_ratio=config.COLD_START_ITEM_RATIO,
        seed=config.SEED,
    )
    train_u, train_i = positive_pairs(
        train_df, threshold=config.POSITIVE_RATING_THRESHOLD
    )
    n_users = processor.n_users
    n_items = processor.n_items
    print(f"SASRec | {args.tag} | users={n_users} items={n_items} train_pairs={len(train_u)}")

    sequences = build_user_sequences(train_u, train_i, train_df)
    ds = SASRecTrainDataset(sequences, n_items, max_len=args.max_len)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=False,
    )

    model = SASRec(
        n_items=n_items,
        hidden=args.hidden,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        max_len=args.max_len,
        dropout=0.2,
    ).to(device)

    losses = train_sasrec(
        model, loader, epochs=args.epochs, lr=args.lr, device=device, patience=10
    )

    # Sequences for inference = full train history (same as CF history)
    recommender = SASRecRecommender(
        model, sequences, device=device, max_len=args.max_len
    )

    test = list(
        zip(
            test_df["userId"].astype(int),
            test_df["itemId"].astype(int),
            test_df["rating"].astype(float),
        )
    )
    evaluator = RecommenderEvaluator(
        test,
        cold_items=processor.cold_items,
        rating_threshold=config.POSITIVE_RATING_THRESHOLD,
    )
    metrics = evaluator.evaluate_all_modes(
        recommender,
        ks=config.EVALUATION_KS,
        n_users=args.eval_users,
        n_neg_samples=config.EVAL_NEG_SAMPLES,
        n_items=n_items,
    )
    for mode, m in metrics.items():
        print_metrics(m, title=f"SASRec / {mode}")

    ckpt_dir = Path(config.CHECKPOINT_DIR)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{args.tag}_sasrec.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "n_items": n_items,
            "n_users": n_users,
            "hidden": args.hidden,
            "max_len": args.max_len,
            "n_layers": args.n_layers,
            "n_heads": args.n_heads,
            "sequences": {str(k): v for k, v in sequences.items()},
            "tag": args.tag,
        },
        ckpt_path,
    )
    print(f"Saved {ckpt_path}")

    out = {
        "name": "sasrec",
        "tag": args.tag,
        "losses": losses[-5:],
        "metrics": metrics,
        "note": (
            "Sequential warm baseline (Kang & McAuley 2018). "
            "Cold-start remains weak without content features — expected."
        ),
    }
    results_dir = Path(config.RESULTS_DIR)
    results_dir.mkdir(parents=True, exist_ok=True)
    dest = results_dir / f"{args.tag}_sasrec.json"
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
