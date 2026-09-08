# Thesis writing notes — kết quả chính thức (bảo vệ)

## Cấu trúc luận văn sau góp ý hội đồng (Overleaf `main.tex`)

1. Introduction  
2. Literature review  
3. Methodology — **cơ sở lý thuyết + ý nghĩa từng phép toán** (inner product, $W$, residual, $\sigma(\alpha)$, BPR, LightGCN $\tilde A$, cosine/FAISS, HR/NDCG)  
4. **Datasets and preprocessing** — schema từng file, field, filter, text $t_i$, cold-start simulation, sparsity  
5. Experiments — bảng ranking, ablation gate, RAG, cross-domain  
6. Conclusion — RQ; **future work: semantic faithfulness trên MiniLM cosine (serving), BERTScore offline**

Phụ lục thêm **Formula glossary**.

## Protocol đánh giá (PHẢI ghi rõ trong luận văn)

1. **Warm / overall ranking:** leave-one-out + rank positive vs **100 negatives ngẫu nhiên** (He et al., WWW 2017).  
   File: `EVAL_NEG_SAMPLES = 100` trong `config.py`.
2. **Item cold-start:** rank **chỉ trong tập cold candidates** (~10% items bị loại khỏi train).  
   Không dùng global top-K (sẽ gần như luôn = 0).
3. Positive interaction: rating ≥ **3.5**.
4. Semantic fusion:  
   \(q'_i = q_i + \sigma(\alpha)\, W e_i\) với \(\alpha\) học được (init ≈ −1.5).  
   Multi-negative BPR: **4** negatives / positive.
5. RAG: FAISS retrieve → GPT-2 generate **chỉ khi** text ngắn + sạch + faithful; không thì **template grounded** (modes: `template` | `llm`). Không còn nối `hybrid` dump.

Nguồn số: `output/results/defense_movielens.json`, `defense_movielens_1m.json`, `experiment_amazon_books.json`, `experiment_ablation_gate.json`, `rag_demo.json`, `cross_domain_metrics.json`, `movielens_sasrec.json`, `movielens_1m_sasrec.json`, `movielens_bert4rec.json`, `movielens_1m_bert4rec.json`.


## Chapter 3 — công thức khớp code

- Encoder: `sentence-transformers/all-MiniLM-L6-v2` (frozen).
- MF/LightGCN + **gated** semantic fusion như trên (`gate_mode`: `learnable` | `fixed`).
- Loss: BPR batched, AMP trên MF (LightGCN tắt AMP vì `sparse.mm`).
- RAG: `rag/explanation_generator.py` — FAISS + GPT-2 có filter; qualitative mặc định sạch nhờ template.


## Chapter 4 — bảng kết quả chính (dùng khi bảo vệ)

### Dataset statistics

| Dataset | #Users | #Items | #Train | #Cold | Sparsity |
|---------|-------:|-------:|-------:|------:|---------:|
| MovieLens small | 610 | 3650 | 80689 | 365 | 0.959 |
| MovieLens 1M | 6040 | 3416 | 883268 | 341 | 0.952 |
| Amazon Books (150k rows → filter) | 645 | 708 | 7020 | 70 | 0.982 |

### Warm ranking (100-neg) + Cold (candidate set) — NDCG@10 / HR@10

#### MovieLens small

| Model | warm NDCG@10 | warm HR@10 | cold NDCG@10 | cold HR@10 |
|-------|-------------:|-----------:|-------------:|-----------:|
| MF | 0.337 | 0.563 | 0.019 | 0.146 |
| **MF+Sem** | **0.389** | **0.669** | **0.202** | **0.638** |
| BERT4Rec | 0.413 | 0.644 | 0.033 | 0.208 |
| SASRec | 0.267 | 0.461 | 0.059 | 0.313 |
| LightGCN | 0.283 | 0.485 | 0.027 | 0.212 |
| LightGCN+Sem | 0.281 | 0.480 | 0.034 | 0.216 |
| Semantic-only | — | — | 0.101 | 0.438 |

#### Amazon Books

| Model | warm NDCG@10 | warm HR@10 | cold NDCG@10 | cold HR@10 |
|-------|-------------:|-----------:|-------------:|-----------:|
| MF | 0.266 | 0.470 | 0.079 | 0.239 |
| **MF+Sem** | **0.279** | **0.497** | **0.275** | **0.594** |
| LightGCN | 0.221 | 0.401 | 0.059 | 0.185 |
| LightGCN+Sem | 0.224 | 0.410 | 0.118 | 0.316 |
| Semantic-only | 0.036 | 0.069 | 0.167 | 0.396 |

#### MovieLens 1M

| Model | warm NDCG@10 | warm HR@10 | cold NDCG@10 | cold HR@10 |
|-------|-------------:|-----------:|-------------:|-----------:|
| MF | 0.301 | 0.524 | 0.034 | 0.278 |
| **MF+Sem** | 0.336 | 0.588 | **0.152** | **0.614** |
| **BERT4Rec** | **0.559** | **0.785** | 0.034 | 0.223 |
| SASRec | 0.349 | 0.535 | 0.043 | 0.281 |
| LightGCN | 0.300 | 0.526 | 0.019 | 0.188 |
| LightGCN+Sem | 0.306 | 0.542 | 0.147 | 0.568 |

### Gate ablation (MovieLens small, **80 epochs**)

Nguồn: `experiment_ablation_gate.json` / `ablation_gate_80_summary.json`

| Model | warm NDCG@10 | warm HR@10 | cold NDCG@10 | cold HR@10 |
|-------|-------------:|-----------:|-------------:|-----------:|
| MF | 0.337 | 0.563 | 0.019 | 0.146 |
| MF+Sem (gated) | 0.389 | 0.669 | 0.202 | 0.638 |
| MF+Sem (ungated) | 0.398 | 0.666 | 0.219 | 0.686 |

Cuối train gated: \(\sigma(\alpha)\approx 0.43\).

**Lợi ích thực tế của learnable gate (khi ungated thắng cold):** không phải tối đa hóa cold HR. Ungated thắng cold vì \(\sigma(\alpha)=1\) bơm hết residual semantic — đúng kênh mà cold item sống. Gated vẫn là mặc định sản phẩm vì: (1) \(\sigma(\alpha)\) đọc/log được; (2) curriculum 0.18→0.43; (3) warm HR không kém; (4) nút giảm semantic khi text nhiễu; (5) baseline cho gate thích nghi sau này. Nếu tối ưu mỗi cột cold trên ML-small → ship ungated.

### Cross-domain (pseudo-label)

HR@10 ≈ 0.673, NDCG@10 ≈ 0.289 — case study semantic retrieval, **không** supervised CDR.

### RAG qualitative + automatic metrics

`rag_demo.json` (5 users × top-5): mode `template`, mean lexical faithfulness ≈ **0.72**, ROUGE-L F1 ≈ **0.44**, BERTScore F1 ≈ **0.84**.  
Script: `python scripts/eval_rag_demo.py --bertscore`.


## Narrative bảo vệ (1 phút)

1. Hybrid **MF + semantic gate** là model chính khi cần cold-start.  
2. Trên warm: BERT4Rec rất mạnh (ML-1M HR@10 **0.785** > MF+Sem 0.588); trên ML-small MF+Sem vẫn nhỉnh (0.669 vs 0.644).  
3. Trên cold-start: MF+Sem nhảy vọt so với CF thuần và sequential (ML-small ~0.64 vs SASRec/BERT4Rec ~0.21–0.31).  
4. Ablation 80ep: cả gated và ungated >> MF; ungated thắng cold HR; giữ gated vì kiểm soát \(\sigma(\alpha)\), không vì thắng mọi cột.  
5. Demo UI CineBridge; RAG grounded + ROUGE-L / BERTScore / faithfulness.


## Không được claim

- Không dùng số +142.8% cũ từ demo giả.  
- Không nói warm NDCG full-catalog ~0.03 là “kết quả chính” — đó là full-ranking khó, chỉ phụ lục.  
- Không nói GPT-2 faithfulness 0.95 (file toy) là kết quả Chapter 4.  
- Cross-domain = semantic retrieval case study (không có shared users).
