# Project Status — sẵn sàng bảo vệ

## Khớp đề tài

| Yêu cầu | Trạng thái |
|---------|------------|
| MF/LightGCN + LLM metadata | Gated fusion + ablation ungated |
| Cold-start | MF+Sem cold HR@10 ~0.61–0.64 |
| RAG giải thích | FAISS + GPT-2 grounded (`USE_RAG_GENERATOR=True`) |
| Semantic bridge cross-domain | Metric HR@10≈0.67 (pseudo-label) |
| Demo UI | Streamlit + evidence/faithfulness |

## Lệnh hữu ích

```bash
python scripts/run_gate_ablation.py
python scripts/eval_cross_domain.py
python scripts/eval_rag_demo.py
streamlit run app/streamlit_app.py
```

## Luận văn LaTeX
Folder: `C:\Users\ADMIN\Downloads\Thesis_outline` (upload Overleaf).
