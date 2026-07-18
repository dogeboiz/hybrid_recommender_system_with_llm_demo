# Tối ưu train trên RTX 4070 Laptop + i7-14700HX + 32GB RAM

## Cấu hình đã gắn trong `config.py`

| Setting | Giá trị | Lý do |
|---------|---------|--------|
| `DEVICE` | cuda | Dùng GPU |
| `BATCH_SIZE` | 4096 | BPR rất nhẹ; 4070 8GB chịu được batch lớn |
| `USE_AMP` | True | Mixed precision, nhanh hơn, ít VRAM |
| `CUDNN_BENCHMARK` | True | Tối ưu convolution/kernels cố định shape |
| `CF_EMBEDDING_DIM` | 64 | Cân bằng chất lượng / tốc độ |
| Encoder | freeze MiniLM | Encode 1 lần, không backprop qua Transformer |

## Checklist trước khi train dài

1. Cài PyTorch **CUDA** build (không phải CPU-only).
2. Đóng app nặng khác trên GPU (browser nhiều tab, game).
3. Chạy:

```bash
python scripts/download_movielens.py
python train/train_hybrid.py --dataset movies --models mf+sem lightgcn+sem --epochs 50 --batch_size 4096
```

4. Nếu OOM: giảm `--batch_size 2048` hoặc `CF_EMBEDDING_DIM=32`.
5. Nếu còn VRAM: thử `--batch_size 8192`.

## Thứ tự thí nghiệm tiết kiệm thời gian

1. `mf` + `mf+sem` (nhanh) → kiểm tra semantic có giúp cold-start.
2. `lightgcn` + `lightgcn+sem` (chậm hơn vì sparse MM).
3. `semantic_only` baseline.
4. Cross-domain + RAG demos (không cần full CF train).

## Không nên

- Train sample-by-sample (đã bỏ).
- Fine-tune GPT-2 / MiniLM song song với CF trừ khi làm ablation riêng.
- Dùng số từ `demo_visualize.py` trong luận văn.
