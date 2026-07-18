# Tối ưu train trên RTX 4070 Laptop (8GB) + i7-14700HX + 32GB RAM

## Đã bật sẵn trong `config.py`

| Kỹ thuật | Lợi ích |
|----------|---------|
| `DEVICE=cuda` + `USE_AMP=True` | FP16 training — thường nhanh gấp ~1.5–2×, ít VRAM hơn |
| `BATCH_SIZE=4096` | BPR nhẹ — 4070 8GB chịu được; OOM thì giảm 2048 |
| AMP chỉ cho MF | LightGCN dùng sparse.mm (không Half) |
| Freeze Sentence-Transformer | Encode metadata **một lần**, không backprop qua encoder |
| `CUDNN_BENCHMARK=True` | Tối ưu convolution/GEMM cố định shape |
| Precompute `item_semantic` buffer | Fusion chỉ là `Linear` nhỏ trên GPU |

## Checklist trước khi train dài

1. Xác nhận CUDA:
   ```bash
   python -c "import torch; print(torch.cuda.get_device_name(0), torch.version.cuda)"
   ```
2. Đóng Chrome/game nặng nếu cần thêm VRAM headroom.
3. Bắt đầu **MovieLens small** để pipeline ổn, rồi mới `ml-1m` / Books 200k.
4. Theo dõi VRAM:
   ```bash
   nvidia-smi -l 2
   ```
   - Nếu <60% VRAM: tăng `BATCH_SIZE` lên 4096.  
   - Nếu OOM: giảm batch, hoặc `N_LIGHTGCN_LAYERS=2`, hoặc tắt `--rag` khi train.

## Thứ tự chạy đề xuất (hoàn thiện dự án trước, viết luận văn sau)

```text
1. pip install + check CUDA
2. python scripts/download_movielens.py --dataset small
3. python train/run_experiments.py --dataset movies --backbone all --epochs 50 --no_rag
4. (optional) download ml-1m → chạy lại, ghi rõ dataset trong bảng
5. chuẩn bị amazon_books.jsonl → --dataset books
6. python examples/cross_domain_demo.py
7. python examples/rag_faithfulness_demo.py
8. Viết Ch.4 từ output/results/*.json
```


## Mẹo thêm tốc độ

- **Không** load GPT-2 lúc train ranking (`--rag` off mặc định trong runner).  
- Encode metadata với `batch_size=128` trên GPU (đã set trong runner).  
- LightGCN đắt hơn MF (sparse mm mỗi step) — train MF+sem trước để có baseline nhanh.  
- Early stopping (`EARLY_STOP_PATIENCE=8`) tránh epoch thừa.  
- `eval_users=500` mặc định; tăng lên full users khi chạy final paper numbers.

## Ước lượng thời gian (MovieLens small, 4070)

| Model | ~thời gian (50 epoch) |
|-------|------------------------|
| MF / MF+sem | vài phút |
| LightGCN / LGCN+sem | ~10–30 phút tùy batch |

ml-1m và Books subset sẽ lâu hơn rõ — để chạy overnight khi pipeline đã đúng.
