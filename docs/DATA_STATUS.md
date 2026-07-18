# Data & experiment status

## Datasets sẵn sàng

| Dataset | Path | Status |
|---------|------|--------|
| MovieLens latest-small | `data/movielens/` | OK — 610 users, 3650 items |
| MovieLens 1M | `data/movielens_1m/` | OK — 6040 users, 3416 items |
| Amazon Books | `data/amazon_books.jsonl` (~150k rows) | OK — sau filter 645×708 |

## Training settings (defense)

- Epochs: 80 (early stop patience 12)
- Negatives/pos: 4
- Positive threshold: 3.5
- Semantic gate: learnable \(\sigma(\alpha)\)
- Eval warm: 100-neg; cold: candidate ranking

## Kết quả tóm tắt (NDCG@10)

| Dataset | Best warm | Best cold |
|---------|-----------|-----------|
| ML-small | **MF+Sem 0.389** (100-neg) | **MF+Sem 0.202** |
| Books | **MF+Sem 0.279** | **MF+Sem 0.275** |
| ML-1M | **MF+Sem 0.336** | **MF+Sem 0.152** |

Chi tiết bảng: [`THESIS_NOTES.md`](THESIS_NOTES.md) · JSON: `output/results/defense_*.json`, `experiment_*.json`

## Checkpoints UI

- Phim: `models/checkpoints/movies_mf_sem.pt` (= `movielens_mf_sem.pt`)
- Sách: `models/checkpoints/amazon_books_mf_sem.pt`
