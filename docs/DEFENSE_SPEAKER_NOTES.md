# Kịch bản nói / Speaker notes / Lưu ý bảo vệ

**Đề tài:** Integrating Large Language Models into Explanatory Book and Movie Recommender Systems…  
**Học viên:** Phạm Huỳnh Long  

**File kèm:** nội dung hiển thị trên slide → [`DEFENSE_SLIDES.md`](DEFENSE_SLIDES.md)  
**PPTX:** [`Defense_Presentation.pptx`](Defense_Presentation.pptx)  
**Số liệu:** [`THESIS_NOTES.md`](THESIS_NOTES.md)

Dùng file này khi **tập nói** hoặc dán vào Speaker Notes của PowerPoint. Không copy nguyên văn lên slide.

---

## Cách dùng

| Khi làm gì | Dùng file nào |
|------------|---------------|
| Soạn / chỉnh chữ trên slide | `DEFENSE_SLIDES.md` |
| Tập nói, ghi chú dưới slide, Q&A | **file này** |
| Mở trình bày | `Defense_Presentation.pptx` |

Thời lượng gợi ý: **15–20 phút** trình bày + Q&A.

---

# PHẦN A — MỞ ĐẦU (≈ 3 phút)

## SLIDE 1 — Trang bìa

**Ghi chú nói**  
Chào hội đồng, giới thiệu tên, đề tài, GVHD. Nêu 1 câu định vị:

> “Luận văn xây dựng hệ hybrid gợi ý sách/phim: gắn embedding LLM vào CF qua gated semantic fusion, đánh giá cold-start trung thực, và giải thích bằng RAG.”

---

## SLIDE 2 — Mục lục

**Ghi chú nói**  
“Em trình bày theo 7 phần; phần kết quả sẽ dành nhiều thời gian nhất vì có so sánh với SASRec/BERT4Rec.”

---

## SLIDE 3 — Động lực

**Ghi chú nói**  
Hai trụ bài toán: **cold-start** và **explainability**. Books–movies có theme chồng nhau nhưng **không có shared users** → không claim supervised CDR.

**Cấm nói**  
Không nói “LLM sinh ranking cho mọi candidate” — hệ thống không làm vậy.

---

## SLIDE 4 — Thuật ngữ

**Ghi chú nói**  
Nhấn mạnh: *semantic bridge ≠ công thức fusion*. Tránh lẫn “semantic fusion” mơ hồ. Bốn thuật ngữ phải thống nhất suốt buổi.

---

## SLIDE 5 — RQ1–RQ4

**Ghi chú nói**  
Mỗi RQ sẽ được trả lời bằng bảng/số ở phần kết quả — đừng giải hết ở đây, chỉ nêu câu hỏi.

---

## SLIDE 6 — Novelty

**Ghi chú nói**  
Câu then chốt khi hội đồng hỏi novelty:

> “Em không claim invent gating; claim là gói tích hợp + đánh giá trung thực cho cold-start media + explainability.”

So với hybrid cổ điển (Burke): feature-combination trong **một** mục tiêu BPR.  
So với LLM generative ranker: giữ CF cho warm; LLM chủ yếu cho explanation.

---

# PHẦN B — PHƯƠNG PHÁP (≈ 5 phút)

## SLIDE 7 — Kiến trúc

**Ghi chú nói**  
Hai khối prediction / explanation **chia sẻ cùng encoder** → geometry nhất quán. Chỉ vào hình TikZ nếu đã chèn.

---

## SLIDE 8 — Công thức gate

**Ghi chú nói**  
Gate = soft curriculum: tránh semantic “át” CF lúc đầu train. LightGCN: inject ở ego embedding layer-0. Init \(\sigma(\alpha)\approx 0.18\); cuối ablation \(\approx 0.43\).

---

## SLIDE 9 — BPR

**Ghi chú nói**  
Vì sao \(K=4\): cân giữa single-neg cổ điển và softmax đắt. Vì sao \(d=64\): chuẩn MF/LightGCN MovieLens-scale + VRAM laptop.

---

## SLIDE 10 — Protocol (RẤT QUAN TRỌNG)

**Ghi chú nói**  
Nếu cold đánh full-catalog top-10 → CF gần như luôn 0 → **không công bằng** với content method.  
Nhấn: cold HR@10 **không** phải hit rate trên toàn catalogue.

**Cấm nói**  
Không lấy full-catalog NDCG ~0.03 làm “kết quả chính”.

---

## SLIDE 11 — RAG

**Ghi chú nói**  
Ưu tiên groundedness hơn fluency. Template thắng khi GPT-2 ồn — đó là **thiết kế**, không phải thất bại.

---

## SLIDE 12 — Semantic bridge

**Ghi chú nói**  
Gọi đúng tên: *semantic retrieval case study*. Hạn chế: nhiễu pseudo-label. Không nói “đã làm supervised CDR”.

---

# PHẦN C — THỰC NGHIỆM (≈ 2 phút setup + 6–7 phút kết quả)

## SLIDE 13 — Datasets

**Ghi chú nói**  
ML-small: benchmark chính. ML-1M: scale users. Books: text nhiễu hơn → stress-test fusion.

---

## SLIDE 14 — Baselines

**Ghi chú nói**  
Câu trả lời sẵn khi hỏi “sao không UltraGCN?”:

> “Mục tiêu luận văn là content injection under cold-start; sequential (SASRec/BERT4Rec) đã bổ sung để tăng thuyết phục warm. UltraGCN/SimGCL chủ yếu tinh chỉnh warm CF, không thay ablation có/không content.”

---

## SLIDE 15 — ML-small (học thuộc narrative)

**Ghi chú nói**  
1) Cold: MF+Sem **nhảy vọt** (0.146 → 0.638).  
2) Warm: MF+Sem tốt hơn MF; cạnh tranh BERT4Rec (0.669 vs 0.644).  
3) Sequential yếu cold — đúng kỳ vọng (không content).

Đây là slide **headline** của buổi bảo vệ.

---

## SLIDE 16 — ML-1M (trung thực)

**Ghi chú nói**  
**Nói thẳng:** trên log dày, BERT4Rec **thắng warm** (0.785).  
**Đóng góp luận văn** vẫn rõ ở **cold** (0.614 vs 0.223).  
Production khi cần cold-start + một hybrid stack → **MF+Sem**.

Đừng giấu số BERT4Rec — hội đồng thích thái độ trung thực.

---

## SLIDE 17 — Amazon Books

**Ghi chú nói**  
Dù text books nhiễu, cold gain từ gated fusion vẫn lớn. Semantic-only cold khá nhưng warm kém → cần hybrid.

---

## SLIDE 18 — Ablation gate

**Ghi chú nói**  
Trả lời RQ2: ungated có thể thắng cold (0.686); gated là mặc định kiểm soát được (\(\sigma(\alpha)\approx 0.43\)), warm gần như hòa.

---

## SLIDE 19 — Explainability

**Ghi chú nói**  
Đưa 1 ví dụ câu explanation ngắn (liked titles + genres + evidence). Nhắc số: faithfulness ≈ 0.72, ROUGE-L ≈ 0.44, BERTScore ≈ 0.84. Thừa nhận chưa có human study.

---

## SLIDE 20 — Bridge + Demo

**Ghi chú nói**  
Nếu có thời gian: mở demo 30–60 giây. Nếu không: screenshot 1 màn hình CineBridge.

---

# PHẦN D — THẢO LUẬN & KẾT (≈ 3 phút)

## SLIDE 21 — Threats

**Ghi chú nói**  
Tone hội đồng thích: **trung thực > phóng đại**. Liệt kê nhanh protocol dependence, nhiễu text, không so tuyệt đối cross-paper.

---

## SLIDE 22 — Trả lời RQ

**Ghi chú nói**  
Đọc lần lượt RQ1–RQ4 như trên slide; nhấn RQ1 (cold) và RQ2 (gated vs ungated).

---

## SLIDE 23 — Đóng góp

**Ghi chú nói**  
Nhắc lại 5 điểm đóng góp — ngắn, không mở rộng thêm.

---

## SLIDE 24 — Hạn chế & future

**Ghi chú nói**  
Thừa nhận thẳng hạn chế; future work cụ thể (human eval, sequential+semantic, generator mạnh hơn). Không xin lỗi dài.

---

## SLIDE 25 — Kết luận

**Ghi chú nói**  
Câu chốt: encoder-style LLM đủ khi gắn đúng vào CF và đánh giá trung thực. MF+Sem cho cold-start deployable; BERT4Rec cho thấy sequential mạnh warm trên log dày.

Cảm ơn hội đồng; sẵn sàng nhận câu hỏi.

---

## SLIDE 26 — Thank you

**Ghi chú nói**  
“Em xin cảm ơn hội đồng. Em sẵn sàng trả lời câu hỏi.”

---

# PHẦN E — GỢI Ý NÓI KHI CHIẾU SLIDE DỰ PHÒNG

## B1 — MF+Sem vs BERT4Rec

Hai model tối ưu mục tiêu khác nhau; luận văn tối ưu **cold-start hybrid**, không claim luôn #1 warm.

## B2 — Cold candidate ranking

Full catalog → cold gần như không vào top-10 → metric ≈ 0 dù content tốt. Candidate-set làm content quality **đo được**.

## B3 — Hyperparameters

Chỉ nêu khi được hỏi chi tiết; dẫn cite LightGCN / He 2017 / BPR nếu cần.

## B4 — Novelty

Không invent gating → integration + protocols + RAG + bridge + demo + sequential baselines.

## B5 — Không claim

Supervised CDR; LLM-as-ranker end-to-end; faithfulness = human trust; %+ demo cũ.

## B6 — Reproducibility

Chỉ liệt kê lệnh nếu hội đồng hỏi “làm sao tái lập?”

---

# PHẦN F — KỊCH BẢN THỜI GIAN (20 phút)

| Phút | Slide | Nội dung |
|-----:|-------|----------|
| 0–1 | 1–2 | Bìa + outline |
| 1–3 | 3–6 | Động lực, RQ, novelty |
| 3–8 | 7–12 | Method |
| 8–10 | 13–14 | Setup + baselines |
| 10–16 | 15–20 | Results + RAG + demo |
| 16–19 | 21–25 | Discussion + kết luận |
| 19–20 | 26 | Thank you |
| +Q&A | B1–B6 | Dự phòng |

**Nếu chỉ còn 12 phút:** giữ 1–2, 5–6, 8, 10, 15–16, 18, 22, 25–26; rút method và books.

---

# PHẦN G — CHECKLIST TRƯỚC GIỜ BẢO VỆ

- [ ] Nhớ số: ML-small cold **0.638**; ML-1M BERT4Rec warm **0.785**; MF+Sem cold **0.614**
- [ ] Nhớ protocol 100-neg / cold candidates
- [ ] Nhớ câu novelty (không invent gating)
- [ ] Screenshot demo CineBridge sẵn
- [ ] Không mang checkpoint/repo URL lên slide bìa (repo chỉ phụ lục / Q&A)
- [ ] Tập nói slide **15–16** thành thạo (chỗ hội đồng hay hỏi)
- [ ] Đã tách: slides = `DEFENSE_SLIDES.md`, notes = file này

---

# PHẦN H — CẤM NÓI (tóm tắt toàn buổi)

- Không dùng số +142.8% / demo giả cũ  
- Không lấy full-catalog NDCG ~0.03 làm kết quả chính  
- Không nói GPT-2 faithfulness 0.95 (file toy)  
- Không claim supervised CDR / shared users  
- Không claim LLM ranking mọi candidate  
- Không claim MF+Sem luôn thắng warm trên mọi dataset  

---

*Tập nói theo file này; chỉnh chữ trên slide theo `DEFENSE_SLIDES.md`.*
