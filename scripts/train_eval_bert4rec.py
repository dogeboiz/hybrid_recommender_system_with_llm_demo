"""
Train + evaluate BERT4Rec on MovieLens (Sun et al., CIKM 2019).

Cloze (masked-item) training with bidirectional Transformer; next-item
inference via trailing [MASK]. Early-stopping uses a held-out last training
item per user (100-neg HR@10), then final test uses the official LOO split
with full training histories — same protocol as SASRec / MF+Sem.

Usage:
  python scripts/train_eval_bert4rec.py --data_dir data/movielens --epochs 100
  python scripts/train_eval_bert4rec.py --data_dir data/movielens_1m --tag movielens_1m --epochs 80
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
from models.bert4rec import BERT4Rec, BERT4RecRecommender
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
    seqs: Dict[int, List[int]] = defaultdict(list)
    if train_df is not None and "timestamp" in train_df.columns:
        df = train_df.sort_values(["userId", "timestamp"])
        for u, i in zip(df["userId"].astype(int), df["itemId"].astype(int)):
            seqs[int(u)].append(int(i))
    else:
        for u, i in zip(train_u, train_i):
            seqs[int(u)].append(int(i))
    return dict(seqs)


def split_train_val_sequences(
    sequences: Dict[int, List[int]],
) -> Tuple[Dict[int, List[int]], Dict[int, int]]:
    """
    Hold out each user's last training item for validation early-stopping.
    Users with <3 interactions keep full seq for training (no val target).
    """
    train_seqs: Dict[int, List[int]] = {}
    val_targets: Dict[int, int] = {}
    for u, items in sequences.items():
        if len(items) >= 3:
            train_seqs[u] = items[:-1]
            val_targets[u] = items[-1]
        else:
            train_seqs[u] = list(items)
    return train_seqs, val_targets


class BERT4RecTrainDataset(Dataset):
    """One sample = one user sequence; Cloze masks applied in __getitem__."""

    def __init__(
        self,
        sequences: Dict[int, List[int]],
        n_items: int,
        max_len: int = 50,
        mask_prob: float = 0.2,
    ):
        self.n_items = n_items
        self.max_len = max_len
        self.mask_prob = mask_prob
        self.seqs: List[List[int]] = []
        for items in sequences.values():
            if len(items) < 2:
                continue
            self.seqs.append(items[-max_len:])

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, idx):
        items = self.seqs[idx]
        L = len(items)
        tokens = [BERT4Rec.PAD_ID] * (self.max_len - L) + [i + 2 for i in items]
        labels = [-100] * self.max_len

        start = self.max_len - L
        positions = list(range(start, self.max_len))
        masked = [p for p in positions if random.random() < self.mask_prob]
        if not masked:
            masked = [random.choice(positions)]

        for p in masked:
            labels[p] = tokens[p] - 2
            r = random.random()
            if r < 0.8:
                tokens[p] = BERT4Rec.MASK_ID
            elif r < 0.9:
                tokens[p] = random.randint(0, self.n_items - 1) + 2

        return (
            torch.tensor(tokens, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long),
        )


@torch.no_grad()
def validate_hr_at_10(
    model: BERT4Rec,
    train_seqs: Dict[int, List[int]],
    val_targets: Dict[int, int],
    n_items: int,
    device: str,
    max_len: int,
    n_neg: int = 100,
    max_users: Optional[int] = 500,
    seed: int = 42,
) -> float:
    """100-neg Hit Rate@10 on held-out last training items (early-stop signal)."""
    model.eval()
    rng = np.random.default_rng(seed)
    users = [u for u, t in val_targets.items() if train_seqs.get(u)]
    if max_users is not None and len(users) > max_users:
        users = list(rng.choice(users, size=max_users, replace=False))

    hits = 0
    total = 0
    for u in users:
        hist = train_seqs[u]
        pos = val_targets[u]
        seen = set(hist) | {pos}
        negs: List[int] = []
        while len(negs) < n_neg:
            j = int(rng.integers(0, n_items))
            if j not in seen and j not in negs:
                negs.append(j)
        candidates = [pos] + negs

        # trailing [MASK] inference
        hist_trunc = hist[-(max_len - 1) :]
        tokens = [i + 2 for i in hist_trunc] + [BERT4Rec.MASK_ID]
        padded = [BERT4Rec.PAD_ID] * (max_len - len(tokens)) + tokens
        seq = torch.tensor([padded], dtype=torch.long, device=device)
        h = model.encode(seq)[0, -1]
        scores = model.scores_at_positions(h)
        scores[hist] = -1e9

        cand_t = torch.tensor(candidates, dtype=torch.long, device=device)
        cand_scores = scores[cand_t]
        top = cand_t[torch.topk(cand_scores, k=min(10, len(candidates))).indices]
        if pos in set(top.tolist()):
            hits += 1
        total += 1

    return hits / max(total, 1)


def train_bert4rec(
    model: BERT4Rec,
    loader: DataLoader,
    full_sequences: Dict[int, List[int]],
    n_items: int,
    epochs: int,
    lr: float,
    device: str,
    max_len: int,
    patience: int = 15,
    min_epochs: int = 30,
    weight_decay: float = 0.01,
) -> Tuple[List[float], List[float], dict, int]:
    """
    Cloze CE on full train sequences.
    Checkpoint selection: next-item HR@10 predicting each user's last train
    item from the prefix (same 100-neg protocol) — does not remove that item
    from Cloze training, but correlates with test LOO ranking.
    Early-stop patience only counts after min_epochs.
    """
    # Build val pairs from full sequences (prefix -> last)
    train_seqs, val_targets = split_train_val_sequences(full_sequences)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="max", factor=0.5, patience=6, min_lr=1e-6
    )

    losses: List[float] = []
    val_hrs: List[float] = []
    best_hr = -1.0
    bad = 0
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0

    for ep in range(1, epochs + 1):
        model.train()
        total = 0.0
        n_tok = 0
        for seq, labels in tqdm(loader, desc=f"BERT4Rec ep{ep}", leave=False):
            seq = seq.to(device)
            labels = labels.to(device)
            h = model.encode(seq)
            logits = model.scores_at_positions(h)
            loss = F.cross_entropy(
                logits.view(-1, model.n_items),
                labels.view(-1),
                ignore_index=-100,
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            n_mask = int((labels != -100).sum().item())
            total += float(loss.item()) * max(n_mask, 1)
            n_tok += max(n_mask, 1)

        avg = total / max(n_tok, 1)
        losses.append(avg)

        val_hr = validate_hr_at_10(
            model,
            train_seqs,
            val_targets,
            n_items=n_items,
            device=device,
            max_len=max_len,
            n_neg=config.EVAL_NEG_SAMPLES,
        )
        val_hrs.append(val_hr)
        scheduler.step(val_hr)

        improved = val_hr > best_hr + 1e-4
        if improved:
            best_hr = val_hr
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = ep
            if ep >= min_epochs:
                bad = 0
        elif ep >= min_epochs:
            bad += 1

        lr_now = opt.param_groups[0]["lr"]
        print(
            f"  epoch {ep}: loss={avg:.4f}  val_HR@10={val_hr:.4f}  "
            f"best={best_hr:.4f}@ep{best_epoch}  lr={lr_now:.2e}"
        )

        if ep >= min_epochs and bad >= patience:
            print(
                f"  early stop at epoch {ep} "
                f"(best val HR@10={best_hr:.4f} at epoch {best_epoch})"
            )
            break

    model.load_state_dict(best_state)
    return losses, val_hrs, best_state, best_epoch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default=config.MOVIES_DIR)
    parser.add_argument("--tag", default="")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--hidden", type=int, default=getattr(config, "BERT4REC_HIDDEN", 64))
    parser.add_argument("--max_len", type=int, default=getattr(config, "BERT4REC_MAX_LEN", 50))
    parser.add_argument("--n_layers", type=int, default=getattr(config, "BERT4REC_LAYERS", 2))
    parser.add_argument("--n_heads", type=int, default=getattr(config, "BERT4REC_HEADS", 2))
    parser.add_argument("--mask_prob", type=float, default=getattr(config, "BERT4REC_MASK_PROB", 0.2))
    parser.add_argument("--device", default=config.DEVICE)
    parser.add_argument("--eval_users", type=int, default=None)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--min_epochs", type=int, default=30)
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
    print(
        f"BERT4Rec | {args.tag} | users={n_users} items={n_items} "
        f"train_pairs={len(train_u)} device={device}"
    )

    full_sequences = build_user_sequences(train_u, train_i, train_df)
    print(f"  users with sequences={len(full_sequences)}")

    ds = BERT4RecTrainDataset(
        full_sequences, n_items, max_len=args.max_len, mask_prob=args.mask_prob
    )
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=False,
    )
    print(f"  train sequences={len(ds)}  mask_prob={args.mask_prob}")

    model = BERT4Rec(
        n_items=n_items,
        hidden=args.hidden,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        max_len=args.max_len,
        dropout=0.2,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  params={n_params:,}")

    losses, val_hrs, best_state, best_epoch = train_bert4rec(
        model,
        loader,
        full_sequences=full_sequences,
        n_items=n_items,
        epochs=args.epochs,
        lr=args.lr,
        device=device,
        max_len=args.max_len,
        patience=args.patience,
        min_epochs=args.min_epochs,
    )
    model.load_state_dict(best_state)

    # Final test: full official train histories (same as SASRec / CF)
    recommender = BERT4RecRecommender(
        model, full_sequences, device=device, max_len=args.max_len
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
        print_metrics(m, title=f"BERT4Rec / {mode}")

    ckpt_dir = Path(config.CHECKPOINT_DIR)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{args.tag}_bert4rec.pt"
    torch.save(
        {
            "state_dict": best_state,
            "n_items": n_items,
            "n_users": n_users,
            "hidden": args.hidden,
            "max_len": args.max_len,
            "n_layers": args.n_layers,
            "n_heads": args.n_heads,
            "mask_prob": args.mask_prob,
            "sequences": {str(k): v for k, v in full_sequences.items()},
            "tag": args.tag,
            "best_epoch": best_epoch,
            "best_val_hr10": max(val_hrs) if val_hrs else None,
        },
        ckpt_path,
    )
    print(f"Saved {ckpt_path}")

    out = {
        "name": "bert4rec",
        "tag": args.tag,
        "hyperparams": {
            "hidden": args.hidden,
            "max_len": args.max_len,
            "n_layers": args.n_layers,
            "n_heads": args.n_heads,
            "mask_prob": args.mask_prob,
            "epochs_cap": args.epochs,
            "best_epoch": best_epoch,
            "lr": args.lr,
            "batch_size": args.batch_size,
            "early_stop": "val_HR@10_100neg_after_min_epochs",
            "min_epochs": args.min_epochs,
        },
        "losses": losses[-15:],
        "val_hr10": val_hrs[-15:],
        "best_val_hr10": max(val_hrs) if val_hrs else None,
        "metrics": metrics,
        "note": (
            "Bidirectional Cloze sequential baseline (Sun et al. 2019). "
            "Trained on full train sequences; checkpoint selected by "
            "prefix→last-train-item HR@10 (100-neg) after min_epochs. "
            "Cold-start remains weak without content features — expected."
        ),
    }
    results_dir = Path(config.RESULTS_DIR)
    results_dir.mkdir(parents=True, exist_ok=True)
    dest = results_dir / f"{args.tag}_bert4rec.json"
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
