# Nội dung slides bảo vệ luận văn

**Đề tài:** Integrating Large Language Models into Explanatory Book and Movie Recommender Systems for Enhanced Accuracy and Cold-Start Performance  
**Học viên:** Phạm Huỳnh Long  
**GVHD:** TS. Nguyễn Lương Vượng  

**File kèm:** kịch bản nói / speaker notes / lưu ý → [`DEFENSE_SPEAKER_NOTES.md`](DEFENSE_SPEAKER_NOTES.md)  
**PPTX:** [`Defense_Presentation.pptx`](Defense_Presentation.pptx)  
**Số liệu:** [`THESIS_NOTES.md`](THESIS_NOTES.md)

Mỗi mục **SLIDE N** = một slide trên PowerPoint / Google Slides. Chỉ đưa phần bullet / bảng dưới đây lên slide.

---

# PHẦN A — MỞ ĐẦU

## SLIDE 1 — Trang bìa

- Tên đề tài (tiếng Anh, xuống dòng như luận văn)
- Master's Thesis Defense
- Phạm Huỳnh Long
- Supervisor: Dr. Nguyen Luong Vuong
- FPT University — năm hiện tại

---

## SLIDE 2 — Mục lục trình bày

1. Động lực & bài toán  
2. Câu hỏi nghiên cứu & đóng góp  
3. Phương pháp đề xuất  
4. Thiết kế thực nghiệm  
5. Kết quả chính  
6. Demo & hạn chế  
7. Kết luận  

---

## SLIDE 3 — Động lực: vì sao cần hybrid + LLM encoder?

- CF (MF / LightGCN) mạnh khi có lịch sử tương tác (warm)
- Yếu với **item cold-start**: item mới ít/không có cạnh train
- Content-only: thấy cold item nhưng bỏ collective taste
- Giải thích chỉ bằng điểm số → thiếu tin cậy
- Hướng LLM-as-ranker (P5…) đắt phục vụ; luận văn chọn **encoder-style**

---

## SLIDE 4 — Bài toán & thuật ngữ thống nhất

| Thuật ngữ | Nghĩa trong luận văn |
|-----------|----------------------|
| **Hybrid recommender** | Hệ tổng: CF + content |
| **Gated semantic fusion** | \(q'_i = q_i + \sigma(\alpha) W e_i\) |
| **MF+Sem** | MF + gated fusion (mặc định production) |
| **Semantic bridge** | Không gian MiniLM dùng book↔movie retrieval |

---

## SLIDE 5 — Câu hỏi nghiên cứu (RQ1–RQ4)

- **RQ1:** Gated semantic fusion có cải thiện cold HR@10/NDCG@10 so với MF/LightGCN, mà warm không kém CF thuần?
- **RQ2:** Learnable gate vs ungated (\(\sigma(\alpha)=1\))?
- **RQ3:** RAG grounded có đạt grounding đo được (faithfulness + ROUGE-L + BERTScore)?
- **RQ4:** Semantic bridge đo được book→movie dưới pseudo-label?

---

## SLIDE 6 — Đóng góp: cái gì mới / cái gì không mới

**Không mới:** cơ chế gating nói chung (đã có trong DL / multimodal)

**Đóng góp thực sự (integration package):**
1. Frozen Sentence-BERT làm kênh content ổn định (rank + RAG + bridge)
2. Gate học được + ablation 80 epoch gated vs ungated
3. Dual protocol: warm 100-neg / cold candidate-set
4. RAG + filter + ROUGE-L / BERTScore
5. Semantic bridge không shared users + demo CineBridge

---

# PHẦN B — PHƯƠNG PHÁP

## SLIDE 7 — Kiến trúc tổng quan (Figure luận văn)

- Cột trái: metadata → Frozen MiniLM → \(e_i\)
- Cột phải: interactions → MF/LightGCN → \(q_i\)
- Giữa: **gated semantic fusion** → Top-K
- Dưới: FAISS retrieve → Explanation (template / LLM)
- Nhánh: semantic bridge (book↔movie)

![Kiến trúc hybrid](figures/architecture.png)

*(Nguồn: `docs/figures/architecture.png` — sinh lại bằng `python scripts/make_architecture_figure.py`.
Bản nền trong suốt cho slide tối: `architecture_transparent.png`.)*

---

## SLIDE 8 — Gated semantic fusion (công thức chính)

\[
q'_i = q_i + \sigma(\alpha)\, W e_i
\]
\[
\hat y_{ui} = p_u^\top q'_i + b_u + b_i
\]

- \(e_i\): MiniLM (384-d), **frozen**
- \(W\): chiếu 384 → \(d=64\)
- \(\alpha\) học được; init \(-1.5\) ⇒ \(\sigma(\alpha)\approx 0.18\) (bắt đầu gần CF thuần)
- Cuối ablation: \(\sigma(\alpha)\approx 0.43\)

---

## SLIDE 9 — Huấn luyện BPR

- Objective: multi-negative BPR, **K = 4** negatives / positive
- Positive: rating ≥ **3.5**
- Optimizer: Adam, lr \(10^{-3}\), weight decay \(10^{-4}\)
- Epochs: tối đa 80, early-stop patience 12
- Backbone chính production: **MF+Sem (gated)**

---

## SLIDE 10 — Protocol đánh giá

| Chế độ | Cách đánh giá | Metric headline |
|--------|---------------|-----------------|
| **Warm** | LOO + rank positive vs **100 negatives** (He et al. 2017) | HR@10, NDCG@10 |
| **Cold** | Rank **chỉ trong cold candidates** (~10% items) | HR@10, NDCG@10 trong cold pool |

---

## SLIDE 11 — RAG explanations

1. Index metadata/reviews bằng FAISS (cùng MiniLM)
2. Retrieve top-k evidence (k=5)
3. GPT-2 thử sinh ≤ 2 câu **chỉ từ evidence**
4. Chỉ nhận LLM nếu ngắn + sạch + faithful; không thì **template grounded**
5. Metrics: lexical faithfulness + **ROUGE-L** + **BERTScore**

---

## SLIDE 12 — Semantic bridge (book ↔ movie)

- Không shared user IDs → **không** supervised CDR
- Retrieval cosine trong không gian MiniLM
- Pseudo-label: theme keywords / Jaccard ≥ 0.04
- Kết quả case study: HR@10 ≈ **0.673**, NDCG@10 ≈ **0.289**

---

# PHẦN C — THỰC NGHIỆM

## SLIDE 13 — Datasets

| Dataset | Users | Items | Train | Cold | Sparsity |
|---------|------:|------:|------:|-----:|---------:|
| ML-small | 610 | 3650 | 80,689 | 365 | 0.959 |
| ML-1M | 6040 | 3416 | 883,268 | 341 | 0.952 |
| Amazon Books | 645 | 708 | 7,020 | 70 | 0.982 |

- ML: `ratings` + `movies` (title, genres); threshold ≥ 3.5; **không** dùng demographics
- Books: JSONL review (`asin`, `overall`, `summary`, `reviewText`) — text nhiễu
- Chi tiết schema/field: **Chương Datasets** trong luận văn

---

## SLIDE 14 — Baselines & lý do chọn

**Đã chạy cùng protocol:**
- MF, MF+Sem (gated/ungated), LightGCN, LightGCN+Sem, Semantic-only
- **SASRec**, **BERT4Rec** (sequential warm mạnh)

**Giải thích không train UltraGCN / SimGCL / SimpleX:**  
chủ yếu tinh chỉnh warm CF trên đồ thị dày; **không thay** ablation “có/không content” cho cold.

**Không so P5-style LLM ranker:** khác ngân sách serving & paradigm.

---

## SLIDE 15 — Kết quả MovieLens-small (HR@10)

| Model | Warm | Cold |
|-------|-----:|-----:|
| MF | 0.563 | 0.146 |
| **MF+Sem** | **0.669** | **0.638** |
| BERT4Rec | 0.644 | 0.208 |
| SASRec | 0.461 | 0.313 |

> Warm: MF+Sem và BERT4Rec **tương đương** — MF+Sem hơn ở HR@10 (0.669 vs 0.644),
> BERT4Rec hơn ở NDCG@10 (0.413 vs 0.389). Khác biệt rõ rệt nằm ở **cold**.

---

## SLIDE 16 — Kết quả MovieLens-1M (HR@10)

| Model | Warm | Cold |
|-------|-----:|-----:|
| MF | 0.524 | 0.278 |
| MF+Sem | 0.588 | **0.614** |
| **BERT4Rec** | **0.785** | 0.223 |
| SASRec | 0.535 | 0.281 |

---

## SLIDE 17 — Kết quả Amazon Books (HR@10)

| Model | Warm | Cold |
|-------|-----:|-----:|
| MF | 0.470 | 0.239 |
| **MF+Sem** | **0.497** | **0.594** |
| Semantic-only | 0.069 | 0.396 |

---

## SLIDE 18 — Ablation gate (80 epochs, ML-small)

| Model | Warm HR@10 | Cold HR@10 |
|-------|-----------:|-----------:|
| MF | 0.563 | 0.146 |
| MF+Sem gated | 0.669 | 0.638 |
| MF+Sem ungated | 0.666 | **0.686** |

- \(\sigma(\alpha)\approx 0.43\) (gated)
- Ungated **thắng cold** (0.686 vs 0.638) — báo cáo trung thực
- Vẫn chọn **gated** vì kiểm soát được: diagnostic \(\sigma(\alpha)\), curriculum train, warm không kém — **không** vì thắng mọi cột

---

## SLIDE 19 — Explainability metrics

Demo multi-user (5×5):
- Lexical faithfulness ≈ **0.72**
- ROUGE-L F1 ≈ **0.44**
- BERTScore F1 ≈ **0.84**
- Mode điển hình: **template** grounded

**Hạn chế đã thừa nhận**
- Faithfulness/ROUGE: proxy overlap, không = trust người dùng
- Human / GPT-as-judge: future work

---

## SLIDE 20 — Cross-domain + Demo

- Bridge book→movie: HR@10 ≈ **0.673** (pseudo-label)
- UI **CineBridge** (Streamlit): search, like, warm/cold recs, explanation + evidence, transfer

---

# PHẦN D — THẢO LUẬN & KẾT

## SLIDE 21 — Thảo luận & threats to validity

- Cold metrics phụ thuộc candidate-set protocol (đã disclose)
- Amazon text nhiễu; LightGCN dưới MF trên ML-small (sparsity / hyperparams)
- Pseudo-label bridge có nhiễu
- Không so tuyệt đối với paper dùng full-catalog / protocol khác
- BERT4Rec warm mạnh trên ML-1M → không claim “luôn #1 warm”

---

## SLIDE 22 — Trả lời RQ (tóm tắt)

- **RQ1:** Có — cold tăng mạnh; warm ≥ MF; sequential có thể thắng warm trên ML-1M  
- **RQ2:** Ungated có thể nhỉnh cold; **gated** = production mặc định  
- **RQ3:** Có grounding đo được (0.72 / 0.44 / 0.84); chưa human study  
- **RQ4:** Bridge đo được (~0.67 HR@10) dưới pseudo-label, không phải supervised CDR  

---

## SLIDE 23 — Đóng góp chính (nhắc lại trước kết)

1. Hybrid **MF+Sem** với gated semantic fusion + ablation  
2. Dual evaluation protocol trung thực cho warm/cold  
3. Sequential baselines (SASRec/BERT4Rec) cùng protocol  
4. RAG grounded + metrics tự động  
5. Semantic bridge + hệ demo tái lập được  

---

## SLIDE 24 — Hạn chế & hướng tiếp

- Chưa human / GPT-as-judge cho explanation  
- Chưa hybrid hóa sequential + semantic ego  
- Generator còn nhỏ (GPT-2)  
- Chưa supervised CDR (thiếu overlapping accounts)  
- Future: LoRA encoder; **cosine MiniLM cho semantic faithfulness trên serving path** (BERTScore chỉ offline); A/B gated vs ungated  

---

## SLIDE 25 — Kết luận

- Encoder-style LLM đủ để xây hybrid mạnh cho media **khi gắn đúng vào CF và đánh giá trung thực**
- **MF+Sem** khuyến nghị khi ưu tiên **cold-start + một stack triển khai**
- BERT4Rec cho thấy sequential rất mạnh warm trên log dày — luận văn báo cáo trung thực
- Demo + RAG hoàn thiện hệ thống ngoài “một công thức scoring”

---

## SLIDE 26 — Q&A / Thank you

- Thank you  
- Questions welcome  
- Repo (phụ lục): `github.com/dogeboiz/hybrid_recommender_system_with_llm_demo`

---

# PHẦN E — SLIDE DỰ PHÒNG (chỉ chiếu khi bị hỏi)

## B1 — So sánh nhanh MF+Sem vs BERT4Rec

| | Warm (ML-1M) | Cold (ML-1M) | Cần content? |
|--|-------------:|-------------:|:------------:|
| BERT4Rec | **0.785** | 0.223 | Không |
| MF+Sem | 0.588 | **0.614** | Có (MiniLM) |

---

## B2 — Vì sao cold candidate ranking?

- Full catalog: cold item hầu như không vào top-10 toàn cục → metric ≈ 0 dù content tốt
- Candidate-set làm **content quality đo được**

---

## B3 — Hyperparameters

- \(d=64\); LightGCN 3 layers; \(K=4\); 100-neg eval
- \(\alpha_{\mathrm{init}}=-1.5\); MiniLM frozen; gate learnable

---

## B4 — Novelty (nhắc ngắn)

- Không invent gating → integration + protocols + RAG + bridge + demo + sequential baselines

---

## B5 — Những gì **không** claim

- Supervised CDR  
- LLM-as-ranker end-to-end  
- Faithfulness = human trust  
- %+ tuyệt đối kiểu demo cũ  

---

## B6 — Pipeline tái lập (reproducibility)

```
pip install -r requirements.txt
python scripts/run_full_training.py --epochs 80
python scripts/train_eval_sasrec.py ...
python scripts/train_eval_bert4rec.py ...
python scripts/eval_rag_demo.py --bertscore
streamlit run app/streamlit_app.py
```
