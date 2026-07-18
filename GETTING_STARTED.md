# Getting Started

## 1. Environment

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Verify GPU:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
```

## 2. Data

```bash
python scripts/download_movielens.py
```

## 3. Real training (preferred)

```bash
python train/train_hybrid.py --dataset movies --batch_size 4096 --epochs 50
```

Results: `output/results/experiment_movies.json`

## 4. Cross-domain & RAG demos

```bash
python examples/cross_domain_demo.py
python examples/eval_rag_faithfulness.py
```

## 5. What NOT to use as thesis results

- `demo_visualize.py` / PNGs labeled illustrative
- Old proposal claims without matching JSON metrics

## 6. Web UI (bảo vệ)

```bash
python scripts/prepare_demo.py --epochs 25
streamlit run app/streamlit_app.py
```

Mở http://localhost:8501 — chọn checkpoint `movies_mf_sem.pt`.

## GPU tips (RTX 4070)

See `docs/TRAINING_GPU.md`.
