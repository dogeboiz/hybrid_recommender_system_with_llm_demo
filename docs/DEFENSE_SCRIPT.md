# Kịch bản trình bày bảo vệ (word-for-word)

**Đề tài:** Integrating Large Language Models into Explanatory Book and Movie Recommender Systems for Enhanced Accuracy and Cold-Start Performance  
**Học viên:** Phạm Huỳnh Long — **GVHD:** TS. Nguyễn Lương Vượng

**File liên quan**
- Nội dung slide: [`DEFENSE_SLIDES.md`](DEFENSE_SLIDES.md)
- Speaker notes rút gọn: [`DEFENSE_SPEAKER_NOTES.md`](DEFENSE_SPEAKER_NOTES.md)
- Bộ câu hỏi hội đồng: [`DEFENSE_QA.md`](DEFENSE_QA.md)
- Số liệu gốc: [`THESIS_NOTES.md`](THESIS_NOTES.md)

---

## Hướng dẫn dùng kịch bản

- Phần in thường trong khung “**Nói:**” là lời nói **word-for-word**, có thể đọc gần như nguyên văn.
- Phần *[trong ngoặc vuông, in nghiêng]* là **chỉ dẫn sân khấu** (bấm slide, chỉ tay, dừng nhịp) — **không đọc**.
- Tổng thời lượng thiết kế: **18 phút** (đệm 2 phút cho trục trặc), sau đó Q&A.
- Tốc độ mục tiêu: khoảng 130–140 từ/phút. Nếu bị trễ, xem mục “Cắt khẩn cấp” ở cuối.

**Quy ước thuật ngữ khi nói:** giữ nguyên tiếng Anh cho các thuật ngữ chuyên ngành —
*collaborative filtering (CF), cold-start, warm-start, embedding, gated semantic fusion, gate, gated / ungated,
semantic bridge, sequential model, baseline, protocol, metric, faithfulness, groundedness, evidence, retrieval,
frozen encoder, hyperparameter, loss, sparsity, human evaluation.*
Không dịch sang “lọc cộng tác”, “mô hình ngôn ngữ”, “cổng ngữ nghĩa”, “bám bằng chứng”… vì nghe không tự nhiên
và dễ gây hiểu nhầm so với thuật ngữ trong luận văn.

**Ba câu phải thuộc lòng** (dùng khi mất bình tĩnh hoặc bị hỏi bất ngờ):
1. “Đóng góp của em không phải là invent cơ chế gating, mà là gói integration và protocol đánh giá trung thực cho bài toán cold-start có explainability.”
2. “Cold HR@10 của em là hit rate **trong cold candidate set**, không phải trên toàn catalogue.”
3. “Trên log dày như ML-1M, BERT4Rec thắng warm; đóng góp của luận văn nằm ở cold-start.”

---

# MỞ ĐẦU — SLIDE 1 (0:00 – 0:45)

*[Đứng thẳng, nhìn hội đồng, chưa bấm slide]*

> **Nói:**
> Em kính chào Hội đồng. Em là Phạm Huỳnh Long, học viên cao học, thực hiện luận văn dưới sự hướng dẫn của Tiến sĩ Nguyễn Lương Vượng.
>
> Đề tài của em là: *Integrating Large Language Models into Explanatory Book and Movie Recommender Systems for Enhanced Accuracy and Cold-Start Performance*.
>
> Nói ngắn gọn trong một câu: luận văn xây dựng một hybrid recommender system cho sách và phim, trong đó em gắn embedding của LLM vào mô hình collaborative filtering thông qua cơ chế **gated semantic fusion**, đánh giá cold-start theo một protocol trung thực, và sinh explanation cho từng recommendation bằng RAG.
>
> Bài trình bày của em khoảng 18 phút. Em xin phép bắt đầu.

---

# SLIDE 2 — Mục lục (0:45 – 1:10)

*[Bấm sang slide 2]*

> **Nói:**
> Em trình bày theo bảy phần: động lực và bài toán; research questions và đóng góp; phương pháp đề xuất; thiết kế thực nghiệm; kết quả chính; demo cùng các hạn chế; và cuối cùng là kết luận.
>
> Em sẽ dành thời lượng nhiều nhất cho phần kết quả, vì ở đó em có so sánh trực tiếp với hai sequential baseline mạnh là SASRec và BERT4Rec.

---

# PHẦN A — ĐỘNG LỰC & BÀI TOÁN

## SLIDE 3 — Động lực (1:10 – 2:20)

*[Bấm slide 3]*

> **Nói:**
> Các hệ recommender dựa trên collaborative filtering, tiêu biểu là Matrix Factorization và LightGCN, hoạt động rất tốt khi user và item đã có lịch sử tương tác dày. Đây là tình huống **warm-start**.
>
> Nhưng có hai vấn đề tồn tại dai dẳng.
>
> Thứ nhất là **item cold-start**. Một bộ phim hoặc một cuốn sách mới được đưa vào catalogue thì gần như không có cạnh tương tác nào trong training graph. Collaborative filtering thuần không thể học được embedding đáng tin cậy cho những item này. Đây là vấn đề thực tế, vì catalogue phim và sách liên tục mở rộng.
>
> Thứ hai là **explainability**. Hệ thống chỉ trả về một danh sách kèm score thì user không biết vì sao mình được gợi ý như vậy, và niềm tin vào hệ thống bị giảm — đặc biệt trong lĩnh vực giải trí, nơi thị hiếu rất chủ quan.
>
> Một hướng tiếp cận gần đây là dùng LLM trực tiếp làm ranker, ví dụ P5. Hướng này thú vị về khoa học nhưng serving cost rất lớn và khó kiểm soát hallucination. Luận văn của em chọn hướng khác: dùng LLM theo **encoder-style** — frozen encoder sinh embedding, và tận dụng lại toàn bộ hạ tầng training collaborative filtering đã trưởng thành.

*[Dừng một nhịp trước khi sang thuật ngữ]*

---

## SLIDE 5 — Research questions (3:00 – 3:40)

*[Bấm slide 5]*

> **Nói:**
> Từ hai vấn đề trên, em đặt bốn research question.
>
> **RQ1:** gated semantic fusion có cải thiện cold-start metrics so với MF và LightGCN thuần hay không, và có làm giảm chất lượng warm so với CF thuần hay không.
>
> **RQ2:** learnable gate so với phương án ungated thì khác biệt thế nào.
>
> **RQ3:** explanation sinh bằng RAG có đạt mức groundedness đo được hay không, theo lexical faithfulness cùng với ROUGE-L và BERTScore.
>
> **RQ4:** không gian MiniLM dùng chung có hỗ trợ retrieval từ sách sang phim ở mức đo được hay không.
>
> Cả bốn câu hỏi này sẽ được trả lời bằng số liệu ở phần kết quả.

---

## SLIDE 6 — Đóng góp: cái gì mới, cái gì không mới (3:40 – 4:50)

*[Bấm slide 6. Đây là slide quan trọng — nói chậm lại]*

> **Nói:**
> Đây là phần em muốn trình bày thật rõ ràng và trung thực, vì nó liên quan trực tiếp đến novelty của luận văn.
>
> Em **không** claim rằng cơ chế gating là mới. Gating đã là một building block cơ bản trong deep learning và trong multimodal learning từ lâu. Các mô hình như VBPR hay collaborative topic model cũng đã đưa side information vào collaborative filtering.
>
> Đóng góp thực sự của luận văn là một **gói integration và evaluation** dành riêng cho bài toán media recommendation, gồm năm phần.
>
> Một, dùng Sentence-BERT frozen làm content channel duy nhất, ổn định cho cả ba nhiệm vụ: ranking, sinh explanation, và cross-domain retrieval.
>
> Hai, một scalar gate learnable, và được ablation đầy đủ 80 epoch so với phương án ungated.
>
> Ba, một dual evaluation protocol trung thực: warm theo chuẩn 100 negative, còn cold thì rank trong cold candidate set.
>
> Bốn, explanation bằng RAG gắn trực tiếp vào chính ranker đó, có groundedness filter, và có báo cáo ROUGE-L cùng BERTScore.
>
> Năm, một semantic bridge giữa sách và phim trong điều kiện không có shared users, kèm hệ demo reproducible.
>
> So với các hybrid cổ điển theo taxonomy của Burke — vốn trộn score của hai recommender độc lập — em dùng kiểu **feature combination** bên trong **một** BPR objective duy nhất. Còn so với các LLM generative ranker, em giữ collaborative filtering cho warm accuracy và chỉ dùng generation cho phần explanation của top-K.

---

# PHẦN B — PHƯƠNG PHÁP

## SLIDE 7 — Kiến trúc tổng quan (4:50 – 5:40)

*[Bấm slide 7. Dùng tay chỉ vào từng nhánh trên hình]*

> **Nói:**
> Đây là kiến trúc tổng thể, được vẽ theo dạng block diagram như góp ý của thầy hướng dẫn.
>
> Nhánh bên trái là semantic path: metadata của item — với phim là title và genre, với sách là tổng hợp review — được đưa qua MiniLM frozen để tạo ra semantic embedding.
>
> Nhánh bên phải là collaborative path: user–item interaction matrix được đưa qua MF hoặc LightGCN để tạo ra item embedding.
>
> Hai nhánh gặp nhau ở block **gated semantic fusion** ở giữa, cho ra ranked list top-K.
>
> Phía dưới là explanation block: FAISS retrieve evidence, rồi sinh câu explanation theo template hoặc theo generator.
>
> Điểm đáng chú ý về mặt thiết kế: prediction block và explanation block **dùng chung một frozen encoder**. Nhờ vậy, semantic geometry dùng để ranking cũng chính là geometry dùng để retrieve evidence và để bắc semantic bridge.

---

## SLIDE 8 — Công thức gated semantic fusion (5:40 – 6:50)

*[Bấm slide 8]*

> **Nói:**
> Đây là công thức trung tâm của luận văn.
>
> Item embedding sau fusion bằng item embedding gốc của CF, cộng với sigmoid của alpha nhân với ma trận W nhân semantic embedding. Score dự đoán vẫn là tích vô hướng giữa user embedding và item embedding đã fusion, cộng thêm hai bias.
>
> Trong đó, semantic embedding có 384 chiều, lấy từ MiniLM và được **frozen hoàn toàn** — em không fine-tune encoder. Ma trận W project từ 384 chiều về 64 chiều, cùng số chiều với không gian collaborative.
>
> Alpha là **một scalar duy nhất cho toàn model**, được học cùng với các tham số khác. Em khởi tạo alpha bằng âm 1.5, tức sigmoid xấp xỉ 0.18.
>
> Lý do khởi tạo như vậy rất quan trọng: nếu không có gate, magnitude của semantic embedding có thể lấn át các CF embedding vốn được khởi tạo ngẫu nhiên ở giai đoạn đầu training, và làm hỏng tín hiệu warm. Gate đóng vai trò như một **soft curriculum**: model bắt đầu gần như CF thuần, rồi tự tăng trọng số semantic nếu gradient ủng hộ điều đó.
>
> Kết quả thực tế: sau 80 epoch trên MovieLens small, gate hội tụ về khoảng 0.43. Nghĩa là model tự chọn mức pha trộn gần một nửa, chứ không phải do em đặt tay.
>
> Với LightGCN, em inject semantic feature vào ego embedding ở layer 0, rồi mới propagate. Nhờ vậy các cold item — vốn không có cạnh — vẫn giữ được content signal sau khi aggregate.

---

## SLIDE 10 — Evaluation protocol (7:30 – 8:40)

*[Bấm slide 10. Nói chậm, đây là slide dễ bị chất vấn nhất]*

> **Nói:**
> Đây là slide mà em xin phép nhấn mạnh nhất trong phần phương pháp, vì nó quyết định cách đọc mọi con số phía sau.
>
> Em dùng **hai protocol tách biệt**.
>
> Với **warm**, em theo chuẩn leave-one-out của He và cộng sự năm 2017: mỗi user giữ lại một item để test, và rank item đó cùng với 100 negative lấy ngẫu nhiên từ các item user chưa tương tác. Báo cáo HR@10 và NDCG@10.
>
> Với **cold**, em chọn ngẫu nhiên khoảng 10% item và **gỡ toàn bộ training edge** của chúng, để chúng thực sự không có tương tác nào trong tập train. Khi đánh giá, em rank **chỉ trong cold candidate set**.
>
> Lý do phải làm vậy: nếu rank cold item trong toàn bộ catalogue vài nghìn item, thì kể cả một content model rất tốt cũng gần như không bao giờ lọt vào top-10 toàn cục. Metric sẽ xấp xỉ 0, và ta sẽ kết luận sai rằng content vô dụng.
>
> Vì vậy em xin nói rõ để Hội đồng đọc đúng: **cold HR@10 trong luận văn là hit rate bên trong cold candidate set, không phải hit rate trên toàn catalogue.** Em cũng có tính full-catalog metrics, nhưng chỉ để diagnostic trong phụ lục, không dùng làm số liệu chính.

---

## SLIDE 11 — Explanation bằng RAG (8:40 – 9:30)

*[Bấm slide 11]*

> **Nói:**
> Explanation block hoạt động sau khi đã có ranking, và **không làm thay đổi score**.
>
> Pipeline gồm năm bước. Em chunk metadata và review thành các đoạn, encode bằng chính MiniLM encoder, rồi lưu vào FAISS index. Khi cần explanation, hệ thống retrieve 5 evidence chunk liên quan nhất, trong đó luôn bao gồm metadata của chính item được recommend.
>
> Sau đó, GPT-2 được prompt để viết tối đa hai câu **chỉ dựa trên evidence đã retrieve**. Nhưng câu sinh ra chỉ được chấp nhận nếu nó ngắn, sạch, và có faithfulness cạnh tranh được với một grounded template. Nếu không đạt, hệ thống fallback về template.
>
> Em muốn nói rõ: việc template thường thắng GPT-2 trong demo **là kết quả của thiết kế, không phải là thất bại**. Với một generator nhỏ chạy offline, em ưu tiên groundedness hơn là fluency.
>
> Về đo lường, em báo cáo ba metric: lexical faithfulness, ROUGE-L, và BERTScore.

---

## SLIDE 12 — Semantic bridge (9:30 – 10:05)

*[Bấm slide 12]*

> **Nói:**
> Phần cuối của phương pháp là semantic bridge giữa sách và phim.
>
> Điểm cần nói trước: MovieLens và Amazon Books **không có shared users**. Do đó bài toán cross-domain recommendation có supervision theo nghĩa chuẩn là không đặt được. Em không claim đã làm supervised CDR.
>
> Cái em làm là cosine retrieval trong không gian MiniLM dùng chung. Để đo được, em xây pseudo-label dựa trên theme keyword và Jaccard overlap từ ngưỡng 0.04.
>
> Kết quả của case study này là HR@10 khoảng 0.673 và NDCG@10 khoảng 0.289. Em gọi đúng tên nó là **một semantic retrieval case study**, và có ghi rõ hạn chế là pseudo-label noise.

---

# PHẦN C — THỰC NGHIỆM & KẾT QUẢ

## SLIDE 13 — Datasets (10:05 – 10:35)

*[Bấm slide 13]*

> **Nói:**
> Em thực nghiệm trên ba dataset.
>
> MovieLens small với 610 user và 3650 item — đây là benchmark chính.
>
> MovieLens 1M với 6040 user — dùng để kiểm tra tính bền vững khi quy mô user tăng một bậc.
>
> Và Amazon Books, quy mô nhỏ hơn sau khi filter, nhưng phần text nhiễu hơn nhiều vì lấy từ review. Dataset này đóng vai trò stress-test: nếu chất lượng metadata giảm thì semantic fusion còn hiệu quả không.
>
> Cả ba dataset đều rất sparse, sparsity từ 95 đến 98 phần trăm.

---

## SLIDE 14 — Baselines và lý do lựa chọn (10:35 – 11:30)

*[Bấm slide 14]*

> **Nói:**
> Về baseline, đây cũng là một góp ý bắt buộc của thầy hướng dẫn, nên em xin trình bày kỹ.
>
> Nhóm đã chạy đầy đủ cùng một protocol gồm: MF, MF+Sem ở cả hai biến thể gated và ungated, LightGCN và LightGCN+Sem, semantic-only, và **hai sequential model mạnh là SASRec và BERT4Rec**.
>
> Với các graph model cải tiến như UltraGCN, SimGCL hay SimpleX, em xin giải thích lý do không đưa vào thực nghiệm. Các model này chủ yếu refine quá trình training collaborative trên đồ thị dày. Chúng **không thay thế được** ablation cốt lõi của luận văn, vốn là so sánh có content và không có content trong điều kiện cold-start. Vì cold item không có edge, một graph model mạnh hơn vẫn không có gì để propagate.
>
> Còn với các LLM generative ranker kiểu P5, serving budget và cách đánh giá khác hẳn; nếu so sánh sẽ trộn lẫn hai ranking paradigm khác nhau, trong khi thiết kế của em là encoder cộng RAG.

---

## SLIDE 15 — Kết quả MovieLens small (11:30 – 12:40)

*[Bấm slide 15. Đây là slide headline — nói chậm và rõ từng con số]*

> **Nói:**
> Đây là kết quả trên MovieLens small, báo cáo HR@10.
>
> Trước hết là **cold-start**, cột bên phải. MF thuần chỉ đạt 0.146. MF+Sem đạt **0.638**. Đây là mức cải thiện rất lớn, và là kết quả trung tâm của luận văn.
>
> Về **warm**, cột bên trái. MF thuần đạt 0.563, còn MF+Sem đạt 0.669. Nghĩa là việc thêm semantic **không đánh đổi** chất lượng warm — trái lại còn cải thiện.
>
> Bây giờ đến hai sequential baseline. BERT4Rec đạt warm 0.644. Em xin nói chính xác: ở warm trên dataset này, hai model là **tương đương**, mỗi model thắng một metric — MF+Sem cao hơn ở HR@10, còn BERT4Rec cao hơn ở NDCG@10 với 0.413 so với 0.389. SASRec thấp hơn cả hai, warm 0.461.
>
> Nhưng nhìn sang cột cold: BERT4Rec chỉ 0.208, SASRec 0.313 — đều thấp hơn hẳn MF+Sem. Điều này hoàn toàn đúng kỳ vọng: đây là các model **không dùng content**, nên khi item không có lịch sử thì chúng không có tín hiệu để rank.

---

## SLIDE 16 — Kết quả MovieLens 1M (12:40 – 13:40)

*[Bấm slide 16. Giữ giọng bình thản, không phòng thủ]*

> **Nói:**
> Trên MovieLens 1M, em xin báo cáo một kết quả mà em nghĩ cần nói thẳng.
>
> **BERT4Rec thắng warm rõ rệt**: HR@10 đạt 0.785, cao hơn MF+Sem là 0.588. Đây là điều hợp lý: khi interaction log dày hơn và sequence hành vi dài hơn, một bidirectional Transformer khai thác sequential structure rất hiệu quả.
>
> Tuy nhiên, nhìn sang cột cold thì bức tranh đảo ngược. MF+Sem đạt 0.614, còn BERT4Rec chỉ đạt 0.223.
>
> Em cho rằng chính sự tương phản này làm rõ đóng góp của luận văn, chứ không làm yếu nó. Các sequential model tối ưu cho tình huống lịch sử phong phú; còn gated semantic fusion là thứ giúp khôi phục các cold item. Đây là hai mục tiêu khác nhau.
>
> Kết luận thực dụng của em: nếu bài toán deployment đòi hỏi xử lý cold-start tốt trong **một** stack duy nhất, MF+Sem là lựa chọn được khuyến nghị. Còn nếu chỉ tối ưu warm trên log dày, BERT4Rec là lựa chọn mạnh, và em báo cáo điều đó một cách trung thực trong luận văn.

---

## SLIDE 17 — Kết quả Amazon Books (13:40 – 14:10)

*[Bấm slide 17]*

> **Nói:**
> Trên Amazon Books, text nhiễu hơn nhiều vì lấy từ review chứ không phải metadata biên tập.
>
> Dù vậy, xu hướng vẫn giữ nguyên: cold HR@10 tăng từ 0.239 của MF thuần lên 0.594 với MF+Sem. Warm cũng nhích lên, từ 0.470 lên 0.497.
>
> Một quan sát bổ sung đáng chú ý: semantic-only đạt cold khá tốt, 0.396, nhưng warm chỉ có 0.069. Điều này xác nhận rằng content một mình là không đủ — ta cần hybrid chứ không phải content-only.

---

## SLIDE 18 — Gate ablation (14:10 – 14:55)

*[Bấm slide 18]*

> **Nói:**
> Đây là phần trả lời cho RQ2: learnable gate so với ungated.
>
> Em chạy đủ 80 epoch trên MovieLens small. Kết quả: cả hai biến thể có semantic đều vượt xa MF thuần, xác nhận rằng LLM metadata chính là yếu tố tạo ra lợi ích cold-start.
>
> Giữa hai biến thể: bản ungated nhỉnh hơn ở cold, 0.686 so với 0.638. Ở warm thì gần như hòa, 0.666 so với 0.669.
>
> Em vẫn chọn bản **gated** làm default production, vì hai lý do. Thứ nhất, gate cho phép kiểm soát và quan sát được cường độ semantic — em biết model đang pha trộn ở mức 0.43. Thứ hai, warm gần như tương đương nên chi phí đánh đổi là nhỏ.
>
> Em xin nói rõ: em **không** giấu việc bản ungated thắng ở cold. Nó được giữ nguyên trong bảng ablation của luận văn.

---

## SLIDE 19 — Đánh giá chất lượng explanation (14:55 – 15:45)

*[Bấm slide 19]*

> **Nói:**
> Về phần explanation, đây là góp ý bắt buộc thứ ba của thầy hướng dẫn: cần thảo luận rõ hạn chế của lexical faithfulness và bổ sung metric phổ biến nếu có thể.
>
> Em đã bổ sung. Trên một demo nhiều user — 5 user, mỗi user 5 recommendation — kết quả là: lexical faithfulness trung bình khoảng 0.72; ROUGE-L F1 khoảng 0.44; và BERTScore F1 khoảng 0.84.
>
> Một ví dụ explanation thực tế mà hệ thống sinh ra: *“Được gợi ý vì phù hợp với các phim bạn đã thích là Gran Torino và Casino, và khớp với metadata retrieve được của The Godfather. Genre chung gồm Crime, Drama, Mystery, Thriller.”* Câu này ngắn, có dẫn evidence, và user kiểm tra được.
>
> Về hạn chế, em xin thừa nhận thẳng: cả ba metric này đều là **automatic proxy**. Chúng đo mức overlap và semantic similarity với evidence, nhưng **không đo được** liệu user có thấy explanation hữu ích và đáng tin hay không. Human evaluation và protocol GPT-as-a-judge là hướng phát triển tiếp theo, em ghi rõ trong phần future work.

---

## SLIDE 20 — Cross-domain và demo (15:45 – 16:15)

*[Bấm slide 20]*

> **Nói:**
> Về semantic bridge, như đã nói, HR@10 đạt khoảng 0.673 dưới pseudo-label. Về mặt định tính, các nearest neighbor retrieve được thường khớp theme — ví dụ sách về chiến tranh retrieve ra phim war drama — tuy vẫn có trường hợp nhiễu do review text.
>
> Cuối cùng là hệ demo **CineBridge**, viết bằng Streamlit. User có thể search, tạo danh sách yêu thích, nhận recommendation ở cả chế độ warm và cold, xem explanation kèm evidence, và thử chuyển đổi cross-domain giữa sách và phim.

*[Nếu có thời gian và máy sẵn sàng: mở demo 30–60 giây. Nếu không: chỉ vào screenshot]*

---

# PHẦN D — THẢO LUẬN & KẾT LUẬN

## SLIDE 21 — Thảo luận và threats to validity (16:15 – 17:00)

*[Bấm slide 21]*

> **Nói:**
> Em xin nêu các threats to validity của kết quả.
>
> Thứ nhất, cold metrics phụ thuộc vào candidate-set protocol; em đã disclose rõ điều này để không bị đọc nhầm.
>
> Thứ hai, text Amazon nhiễu, và LightGCN trong setup của em lại thấp hơn MF trên MovieLens small — nhiều khả năng do graph trở nên sparse hơn sau khi gỡ edge của cold item, cộng với việc transfer hyperparameter chưa tối ưu. Em ghi nhận LightGCN như một baseline family, không phải model production.
>
> Thứ ba, pseudo-label của semantic bridge có noise, nên đó là case study chứ không phải kết luận về CDR.
>
> Thứ tư, không nên so sánh trực tiếp các con số tuyệt đối của em với các paper dùng full-catalog protocol hoặc sequential protocol khác, nếu không align protocol trước.
>
> Và thứ năm, như đã trình bày, BERT4Rec mạnh hơn ở warm trên ML-1M, nên em không claim model của mình luôn đứng đầu ở warm.

---

## SLIDE 22 — Trả lời bốn research question (17:00 – 17:30)

*[Bấm slide 22]*

> **Nói:**
> Tóm lại bốn research question.
>
> RQ1: có. Gated semantic fusion cải thiện mạnh cold-start, và warm không kém CF thuần; tuy nhiên sequential model có thể thắng warm trên dữ liệu dày.
>
> RQ2: bản ungated có thể nhỉnh hơn ở cold, nhưng bản gated là default vì kiểm soát được, với warm gần như tương đương.
>
> RQ3: có, groundedness đo được với ba metric; nhưng chưa có human evaluation.
>
> RQ4: có, bridge đo được ở mức khoảng 0.67 dưới pseudo-label, và em không đánh đồng với supervised CDR.

---

## SLIDE 23 — Đóng góp chính (17:30 – 17:50)

*[Bấm slide 23]*

> **Nói:**
> Năm đóng góp chính của luận văn: model hybrid MF+Sem với gated semantic fusion kèm ablation đầy đủ; dual evaluation protocol trung thực cho warm và cold; bổ sung hai sequential baseline SASRec và BERT4Rec cùng protocol; explanation block bằng RAG có groundedness filter và có automatic metrics; và semantic bridge kèm hệ demo reproducible.

---

## SLIDE 24 — Hạn chế và hướng phát triển (17:50 – 18:15)

*[Bấm slide 24]*

> **Nói:**
> Về hạn chế: em chưa thực hiện human evaluation hoặc GPT-as-a-judge cho explanation; chưa kết hợp sequential model với semantic feature; generator còn nhỏ là GPT-2; và chưa có supervised CDR vì thiếu shared users.
>
> Hướng phát triển tiếp theo gồm: kết hợp sequential encoder với gated semantic ego feature; adapt encoder bằng LoRA mà vẫn giữ được semantic bridge; dùng generator mạnh hơn có citation constraint; human evaluation; và online A/B test giữa hai biến thể gate.

---

## SLIDE 25 — Kết luận (18:15 – 18:40)

*[Bấm slide 25. Chậm lại, đây là phần đọng lại]*

> **Nói:**
> Kết luận của em gồm ba ý.
>
> Thứ nhất, về mặt khoa học: LLM theo **encoder-style** đã đủ để xây dựng một hybrid mạnh cho media domain, với điều kiện là được gắn đúng cách vào collaborative filtering và được đánh giá một cách trung thực. Không nhất thiết phải dùng LLM generative làm ranker.
>
> Thứ hai, về mặt thực tiễn: MF+Sem là lựa chọn được khuyến nghị khi ưu tiên cold-start và cần một deployment stack duy nhất. Trong khi đó, kết quả BERT4Rec cho thấy sequential model rất mạnh ở warm trên log dày — và em báo cáo điều này một cách minh bạch.
>
> Thứ ba, về mặt hệ thống: RAG block, semantic bridge và hệ demo làm cho luận văn trở thành một hệ thống hoàn chỉnh và reproducible, chứ không chỉ là một scoring formula.

---

## SLIDE 26 — Cảm ơn (18:40 – 18:50)

*[Bấm slide 26]*

> **Nói:**
> Phần trình bày của em đến đây là hết. Em xin chân thành cảm ơn thầy hướng dẫn đã đồng hành, và cảm ơn Hội đồng đã lắng nghe. Em sẵn sàng nhận câu hỏi ạ.

*[Đứng yên, nhìn hội đồng, không ngồi xuống, không nghịch chuột]*

---

# PHỤ LỤC KỊCH BẢN

## Cắt khẩn cấp (khi chỉ còn 12 phút)

Giữ slide: **1, 2, 5, 6, 8, 10, 15, 16, 18, 22, 25, 26**.

Rút gọn cách nói:
- Slide 3–4: gộp thành 1 câu — “Hai vấn đề chính là cold-start và explainability; em dùng bốn thuật ngữ thống nhất như trên slide.”
- Slide 7, 9, 11–14, 17, 19–21: chỉ nêu tiêu đề và một câu kết luận cho mỗi slide.
- Không mở demo, chỉ chiếu screenshot.

## Câu chuyển tiếp (transition) dự phòng

| Từ → đến | Câu nói |
|---|---|
| Động lực → RQ | “Từ hai vấn đề này, em hình thành bốn research question.” |
| RQ → Novelty | “Trước khi vào phương pháp, em xin làm rõ novelty, vì đây là điểm thầy hướng dẫn yêu cầu bổ sung.” |
| Novelty → Method | “Sau đây em đi vào chi tiết kỹ thuật.” |
| Method → Experiments | “Đó là toàn bộ phương pháp. Em chuyển sang phần thực nghiệm.” |
| Results → Discussion | “Từ các kết quả này, em xin thảo luận về threats to validity.” |
| Discussion → Conclusion | “Cuối cùng, em xin tóm tắt lại.” |

## Xử lý sự cố khi trình bày

| Tình huống | Cách xử lý |
|---|---|
| Máy chiếu lỗi | “Em xin phép trình bày tiếp bằng lời trong lúc chờ.” — tiếp tục theo kịch bản, không dừng |
| Demo không chạy | Chuyển ngay sang screenshot; nói “Để tiết kiệm thời gian của Hội đồng, em xin dùng ảnh chụp màn hình.” |
| Quên số | Nói khoảng: “khoảng 60 phần trăm” — sau đó mở slide backup B1/B3 để tra |
| Bị ngắt giữa chừng | Dừng ngay, lắng nghe hết câu hỏi, trả lời, rồi nói “Em xin phép trình bày tiếp ạ.” |
| Vượt giờ | Nhảy thẳng tới slide 22 (trả lời RQ) rồi slide 25 (kết luận) |

## Nhắc nhở về ngôn ngữ cơ thể

- Nhìn luân phiên từng thành viên hội đồng, không nhìn chằm chằm màn hình.
- Khi nói số liệu: chỉ tay vào bảng, dừng nửa giây sau mỗi con số quan trọng.
- Không nói “em nghĩ là”, “hình như”, “chắc là” khi nêu kết quả đã đo — nói khẳng định.
- Khi thừa nhận hạn chế: giữ giọng bình thản, **không xin lỗi dài dòng**.
