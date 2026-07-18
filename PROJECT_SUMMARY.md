# PROJECT SUMMARY (trạng thái trung thực)

## Đã hoàn thiện trong codebase

1. **MF + semantic fusion** (`models/matrix_factorization.py`)  
   Item vector: `q + W @ e_semantic`.

2. **LightGCN + semantic init** — đã được **wire** vào `HybridRecommender` và train BPR.

3. **Batched BPR training** với AMP / large batch (GPU).

4. **Cold-start protocol** — 10% items bị loại khỏi train (`data_processing/splits.py`).

5. **Cross-domain semantic bridge** — `recommend_cross_domain`, demo `examples/cross_domain_demo.py`.

6. **RAG thật** — FAISS index + retrieve + generate + faithfulness metric.

7. **Experiment runner** — baselines: MF, LightGCN, semantic-only, MF+sem, LightGCN+sem; metrics warm/cold/all.

## Chưa / ngoài phạm vi code

- Số liệu luận án chỉ có sau khi bạn chạy `train/train_hybrid.py` trên máy có data.
- PDF proposal cũ có claim (+142.8%, v.v.) — **không còn được coi là kết quả** cho đến khi thay bằng JSON trong `output/results/`.
- UI Streamlit: tuỳ chọn, chưa ưu tiên.

## Workflow đề xuất

1. `python scripts/download_movielens.py`
2. `python train/train_hybrid.py --dataset movies`
3. `python examples/cross_domain_demo.py`
4. `python examples/eval_rag_faithfulness.py`
5. Viết Chapter 4 từ `output/results/experiment_movies.json` (xem `docs/THESIS_NOTES.md`)
