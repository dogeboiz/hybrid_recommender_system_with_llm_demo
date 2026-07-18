# Hybrid Recommender System with LLM Semantic Bridge + RAG

Hệ thống khuyến nghị sách/phim kết hợp **Matrix Factorization / LightGCN** với **semantic embeddings** (Sentence-Transformers) và pipeline **RAG** để sinh giải thích có căn cứ.

> **Trạng thái (honest):** Đây là bản triển khai nghiên cứu có thể train thật (BPR + CUDA).  
> Script `demo_visualize.py` chỉ tạo hình **minh họa** — **không** dùng số liệu demo trong chương Kết quả luận án.

## Điểm chính (khớp đề tài)

| Thành phần | Triển khai |
|---|---|
| MF + gated semantic fusion | \(q'_i = q_i + \sigma(\alpha) W e_i\) (encoder đóng băng; `gate_mode=learnable`) |
| LightGCN + semantic | \(E^{(0)}_{item} = E_{ID} + \mathrm{gate}\cdot\mathrm{proj}(E_{sem})\) rồi propagate |
| Semantic bridge cross-domain | Không gian embedding chung sách↔phim (`recommend_cross_domain`) |
| RAG explanations | FAISS retrieve + GPT-2 (chỉ nhận khi sạch/faithful) hoặc template grounded |
| Cold-start protocol | 10% items chỉ xuất hiện ở test; rank trong cold candidates |
| Training | Batched **BPR**, AMP trên CUDA, batch lớn (tối ưu RTX 4070) |
| Gate ablation | `python scripts/run_gate_ablation.py` (80 epochs) |

## Yêu cầu phần cứng gợi ý

Đã tinh chỉnh mặc định cho **RTX 4070 Laptop (8GB) + 32GB RAM**:

- `BATCH_SIZE=4096`, `USE_AMP=True`, `CUDNN_BENCHMARK=True`
- Precompute semantic embeddings một lần rồi freeze encoder
- `num_workers=0` trên Windows+CUDA (tránh overhead spawn)

## Cài đặt

```bash
cd hybrid_recommender_system_with_llm_demo
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Dữ liệu

```bash
# MovieLens (ml-latest-small) — đủ để chạy end-to-end nhanh
python scripts/download_movielens.py

# (Tuỳ chọn) MovieLens 1M: tải từ GroupLens, giải nén ratings.dat + movies.dat vào data/movielens/

# Amazon Books: đặt JSON/JSONL reviews vào data/amazon_books.jsonl
```

## Giao diện web (Streamlit)

```bash
pip install streamlit
# Nếu chưa có checkpoint demo:
python scripts/prepare_demo.py --epochs 25

streamlit run app/streamlit_app.py
```

Mở trình duyệt (thường `http://localhost:8501`). UI có **2 tab**:

- **Phim** — tìm / thích / gợi ý (MovieLens) + cầu nối sách → phim  
- **Sách** — tìm / thích / gợi ý (Amazon Books) + cầu nối phim → sách  

Checkpoint: `movies_mf_sem.pt`, `amazon_books_mf_sem.pt`.

## Demo phụ trợ

```bash
python examples/example_usage.py          # toy pipeline
python examples/cross_domain_demo.py      # semantic bridge sách↔phim
python examples/eval_rag_faithfulness.py  # RAG + faithfulness
python demo_visualize.py                  # ILLUSTRATIVE figures only
```

## Cấu trúc

```
models/           # MF, LightGCN, semantic bridge, hybrid
data_processing/  # MovieLens, Amazon Books, cold-start splits
rag/              # FAISS RAG explanation generator
train/            # BPR training + multi-baseline experiments
utils/            # metrics, warm/cold evaluator
examples/         # usage / cross-domain / RAG eval
scripts/          # download helpers
docs/THESIS_NOTES.md  # ghi chú viết luận văn (sau khi có số thật)
```

## Lưu ý học thuật

- Gọi encoder là **pretrained language model / SentenceTransformer**, không overclaim “LLM” cho MiniLM.
- Generation dùng GPT-2 local (có thể đổi model lớn hơn nếu còn VRAM).
- Chỉ báo cáo số từ `train/train_hybrid.py` / `output/results/`, không từ `demo_visualize.py`.
