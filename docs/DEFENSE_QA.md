# Bộ câu hỏi hội đồng & câu trả lời chuẩn bị

**Cách dùng:** mỗi câu gồm ba phần.
- **Trả lời ngắn (20–40 giây)** — nói ngay phần này trước.
- **Chi tiết bổ sung** — chỉ nói khi hội đồng hỏi sâu thêm hoặc còn thời gian.
- **Bẫy cần tránh** — điều tuyệt đối không được nói.

**Nguyên tắc chung khi trả lời**
1. Nghe **hết** câu hỏi, dừng 1 nhịp, rồi mới nói. Không cắt lời giám khảo.
2. Nếu chưa rõ: “Dạ, em xin phép xác nhận lại: thầy/cô đang hỏi về … đúng không ạ?”
3. Nếu không biết: “Dạ, phần này em chưa thực nghiệm nên chưa có số liệu để khẳng định. Em ghi nhận và xin đưa vào hướng phát triển.” — **Đây là câu trả lời hợp lệ, không mất điểm.** Đoán bừa mới mất điểm.
4. Mọi con số phải nói kèm protocol: *“cold HR@10 trong cold candidate set”*, không nói trống “HR@10”.
5. Giữ nguyên thuật ngữ tiếng Anh khi nói — *collaborative filtering (CF), cold-start, embedding, gate, gated / ungated,
   sequential model, baseline, protocol, metric, groundedness, evidence, retrieval, frozen encoder, human evaluation* —
   không dịch thành “lọc cộng tác”, “mô hình ngôn ngữ”, “bám bằng chứng”… (thống nhất với [`DEFENSE_SCRIPT.md`](DEFENSE_SCRIPT.md)).

**Bảng số liệu tra nhanh** (mở sẵn [`THESIS_NOTES.md`](THESIS_NOTES.md) trên máy)

| ML-small | warm NDCG | warm HR | cold NDCG | cold HR |
|---|---:|---:|---:|---:|
| MF | 0.337 | 0.563 | 0.019 | 0.146 |
| **MF+Sem** | 0.389 | **0.669** | **0.202** | **0.638** |
| BERT4Rec | **0.413** | 0.644 | 0.033 | 0.208 |
| SASRec | 0.267 | 0.461 | 0.059 | 0.313 |
| LightGCN | 0.283 | 0.485 | 0.027 | 0.212 |
| Semantic-only | — | — | 0.101 | 0.438 |

| ML-1M | warm NDCG | warm HR | cold NDCG | cold HR |
|---|---:|---:|---:|---:|
| MF | 0.301 | 0.524 | 0.034 | 0.278 |
| MF+Sem | 0.336 | 0.588 | **0.152** | **0.614** |
| **BERT4Rec** | **0.559** | **0.785** | 0.034 | 0.223 |
| SASRec | 0.349 | 0.535 | 0.043 | 0.281 |
| LightGCN+Sem | 0.306 | 0.542 | 0.147 | 0.568 |

Khác: gate ≈ **0.43**; ungated cold HR **0.686** vs gated 0.638; RAG faith **0.72** / ROUGE-L **0.44** / BERTScore **0.84**; cross-domain HR@10 **0.673**.

---

# NHÓM A — TÍNH MỚI & ĐÓNG GÓP
*(Nhóm nguy hiểm nhất. Chuẩn bị kỹ nhất.)*

### A1. “Gating không phải là mới. Vậy đóng góp khoa học của em là gì?”

**Trả lời ngắn:** Dạ, em hoàn toàn đồng ý là cơ chế gating không mới, và trong luận văn em đã ghi rõ điều đó ở phần đóng góp. Cái em nhận là mới **không phải công thức**, mà là **gói tích hợp và protocol đánh giá**: một frozen encoder duy nhất phục vụ đồng thời ba nhiệm vụ — ranking, sinh explanation, và bắc semantic bridge — kết hợp với một protocol đánh giá kép tách bạch warm và cold, cùng ablation gate đầy đủ 80 epoch.

**Chi tiết bổ sung:** Điểm khác biệt về mặt kỹ thuật so với classical hybrid theo taxonomy của Burke: em không trộn score của hai recommender độc lập (weighted/switching hybrid), mà đưa content vào **bên trong** item representation và tối ưu bằng **một** BPR objective duy nhất — tức là feature-combination hybrid. Còn khác biệt so với VBPR: VBPR ghép content feature như một thành phần cộng cố định, còn ở đây cường độ pha trộn là tham số học được và quan sát được, hội tụ về 0.43 chứ không phải do em đặt tay.

**Bẫy cần tránh:** Không được nói “gating của em là mới”. Nói vậy là tự tạo lỗ hổng.

---

### A2. “Nếu chỉ là tích hợp thì đây là kỹ thuật (engineering), sao gọi là nghiên cứu?”

**Trả lời ngắn:** Dạ, em nghĩ ranh giới nằm ở chỗ có **câu hỏi kiểm chứng được** hay không. Luận văn của em đặt bốn câu hỏi nghiên cứu và trả lời bằng thực nghiệm có kiểm soát: ablation gated/ungated, có/không content, và so sánh với hai họ baseline khác nhau trên cùng một protocol. Kết quả có phần trái với kỳ vọng ban đầu — ví dụ bản ungated lại tốt hơn ở cold, và BERT4Rec thắng warm trên ML-1M — và em báo cáo cả hai, chứ không chọn số liệu có lợi.

**Chi tiết bổ sung:** Một phát hiện có giá trị tri thức là sự **phân ly giữa warm và cold**: chất lượng warm cao không hề dự báo chất lượng cold. BERT4Rec đạt warm HR 0.785 trên ML-1M nhưng cold chỉ 0.223. Điều này cho thấy việc chỉ báo cáo một metric warm tổng hợp có thể che giấu hoàn toàn năng lực cold-start của mô hình.

---

### A3. “So với VBPR / DropoutNet / CB2CF thì mô hình của em khác gì?”

**Trả lời ngắn:** Dạ, cả ba dòng đó đều đưa content vào collaborative filtering nên về nguyên lý là cùng họ. Khác biệt trong luận văn em là: nguồn content là **sentence embedding từ frozen encoder** thay vì đặc trưng ảnh CNN như VBPR; cường độ trộn là **một learnable gate và đọc được**; và quan trọng nhất là encoder đó được **tái sử dụng cho RAG và cho cross-domain bridge**, nên hệ thống chỉ cần một representation space duy nhất.

**Chi tiết bổ sung:** DropoutNet giải cold-start bằng cách huấn luyện có dropout đầu vào để mô hình quen với việc thiếu CF signal — đó là hướng bổ sung chứ không mâu thuẫn, và em có thể kết hợp trong tương lai. Em chưa thực nghiệm so sánh trực tiếp với DropoutNet, đây là hạn chế em ghi nhận.

**Bẫy cần tránh:** Đừng khẳng định “tốt hơn VBPR” khi chưa chạy VBPR.

---

### A4. “Tại sao dùng MiniLM mà không dùng GPT-4 / LLM lớn để sinh embedding?”

**Trả lời ngắn:** Dạ, có ba lý do. Thứ nhất là chi phí: MiniLM 384 chiều chạy được offline trên GPU laptop, encode toàn bộ catalogue một lần rồi cache, inference cost gần như bằng không. Thứ hai là tính tái lập: mô hình mở, phiên bản cố định, hội đồng có thể chạy lại đúng kết quả. Thứ ba là bài toán: metadata phim/sách là văn bản ngắn, sentence-embedding chất lượng cao đã đủ để phân biệt theme và genre.

**Chi tiết bổ sung:** Em cũng lưu ý rằng thay encoder mạnh hơn là một thay đổi **trực giao** với đóng góp của luận văn — cấu trúc gated fusion không đổi, chỉ đổi `e_i`. Đó là lý do em thiết kế encoder như một thành phần thay thế được, và ghi trong future work là thích nghi encoder bằng LoRA.

---

### A5. “Đóng góp có đủ tầm cho một luận văn thạc sĩ không?”

**Trả lời ngắn:** Dạ, em xin để Hội đồng đánh giá, nhưng em xin nêu khối lượng đã thực hiện: ba dataset, tám cấu hình mô hình chạy trên cùng một protocol trong đó có hai sequential Transformer em tự cài đặt và huấn luyện, một ablation gate 80 epoch, một RAG block có đo bằng ba metric tự động, một case study cross-domain, và một hệ demo hoàn chỉnh. Toàn bộ mã nguồn và checkpoint đều tái lập được.

---

# NHÓM B — PHƯƠNG PHÁP & CÔNG THỨC

### B1. “α là vô hướng hay theo từng item? Tại sao không dùng per-item gate?”

**Trả lời ngắn:** Dạ, α là **một vô hướng duy nhất cho toàn mô hình**, khởi tạo −1.5 tương ứng sigmoid ≈ 0.18. Em chọn vô hướng vì hai lý do: nó chỉ thêm đúng một tham số nên không có nguy cơ overfit, và quan trọng hơn là nó **đọc được** — em có thể báo cáo mô hình tự hội tụ về mức pha trộn 0.43.

**Chi tiết bổ sung:** Per-item gate, dạng `σ(w·[q_i; e_i])`, là hướng mở rộng hợp lý và về lý thuyết mạnh hơn, vì cold item nên mở gate rộng còn warm item nên khép lại. Nhưng có một rủi ro cụ thể: gate đó phụ thuộc `q_i`, mà với cold item `q_i` chỉ là embedding khởi tạo ngẫu nhiên chưa được cập nhật, nên tín hiệu điều khiển gate ở đúng chỗ ta cần nhất lại là nhiễu. Em chưa thực nghiệm phương án này và ghi vào future work.

**Bẫy cần tránh:** Đừng nói “per-item gate chắc chắn tốt hơn” — đó là suy đoán chưa đo.

---

### B2. “Tại sao khởi tạo α = −1.5 mà không phải 0?”

**Trả lời ngắn:** Dạ, α = 0 tương ứng gate 0.5, tức ngay từ epoch đầu tiên phần semantic đã đóng góp một nửa biên độ. Lúc đó các CF embedding còn là nhiễu ngẫu nhiên, nên gradient sẽ bị chi phối bởi thành phần semantic vốn đã cố định và có cấu trúc — mô hình có xu hướng thoái hóa về content-only. Khởi tạo −1.5 cho gate ≈ 0.18 để mô hình bắt đầu gần với MF thuần rồi tự mở gate, giống một soft curriculum.

**Chi tiết bổ sung:** Bằng chứng gián tiếp cho lập luận này là mô hình semantic-only: trên Amazon Books nó đạt cold 0.396 nhưng warm chỉ 0.069. Tức là nếu để semantic lấn át, ta mất gần hết năng lực warm.

---

### B3. “Nếu gate hội tụ về 0.43 thì có khác gì đặt cứng 0.43 không?”

**Trả lời ngắn:** Dạ, về giá trị cuối cùng thì gần như tương đương, và đó chính là một quan sát trung thực em nêu trong luận văn. Khác biệt nằm ở **quỹ đạo huấn luyện**: learnable gate đi từ 0.18 lên 0.43, nên các epoch đầu ưu tiên học CF signal. Đặt cứng 0.43 từ đầu là một cấu hình khác và em chưa chạy riêng.

**Chi tiết bổ sung:** Điều em **đã** chạy là biến thể ungated, tức tương đương đặt cứng ≈ 1.0. Kết quả: cold HR 0.686 so với 0.638 của bản gated, warm gần như hòa (0.666 vs 0.669). Nên nếu Hội đồng đánh giá thuần theo metric cold, bản ungated đang thắng — em không giấu điều này.

**Bẫy cần tránh:** Đừng nói “learnable gate luôn tốt hơn”. Số liệu của chính em bác bỏ điều đó.

---

### B4b. “Lợi ích thực tế của learnable gate là gì nếu ungated cao hơn ở cold?”

**Trả lời ngắn:** Dạ, lợi ích thực tế **không phải** điểm cold HR. Lợi ích là **kiểm soát và quan sát**: một số σ(α) để log khi deploy, curriculum lúc train, và khả năng hạ semantic khi text kém chất lượng. Ungated luôn cộng đủ W e — mạnh hơn khi content sạch và bài toán thiên cold, nhưng không có nút chỉnh. Em coi gated là mặc định sản phẩm; ungated là biến thể ablation (và là ứng viên ship nếu traffic chủ yếu là item mới + metadata kiểu MovieLens).

---

### B4. “Vậy tại sao vẫn chọn bản gated làm mặc định khi bản ungated tốt hơn ở cold?”

**Trả lời ngắn:** Dạ, đây là quyết định kỹ thuật có đánh đổi và em xin nêu rõ. Khoảng cách cold HR@10 là 0.048 (ungated 0.686 vs gated 0.638); warm HR@10 gần như hòa (gated 0.669 vs ungated 0.666). Em **không** chọn gated vì nó thắng cold. Em chọn gated vì năm lý do vận hành đã viết trong luận văn: (1) σ(α)≈0.43 là một **diagnostic đọc được** — biết mô hình đang dựa vào content bao nhiêu; (2) quỹ đạo học là soft curriculum, từ 0.18 lên 0.43, epoch đầu ưu tiên CF; (3) warm không bị đánh đổi; (4) khi metadata nhiễu (Amazon review) gate < 1 là nút giảm biên độ semantic mà không sửa W; (5) scalar gate là baseline cho per-item gate sau này. Nếu Hội đồng ưu tiên **một** metric cold trên MovieLens small, bản ungated là lựa chọn hợp lý — em báo cáo đủ số để người đọc tự quyết định.

---

### B5. “Tại sao chọn 4 negative? Có sensitivity analysis không?”

**Trả lời ngắn:** Dạ, 4 negative là điểm cân bằng giữa BPR gốc dùng 1 negative — nhiễu gradient cao — và sampled-softmax dùng vài chục đến vài trăm negative — tốn kém hơn nhiều. Em chưa chạy sensitivity analysis đầy đủ theo số negative, đây là hạn chế em ghi nhận. Điểm em đảm bảo là **mọi mô hình đều dùng cùng một cấu hình**, nên so sánh giữa các mô hình vẫn công bằng.

---

### B6. “Tại sao ngưỡng positive là 3.5 mà không phải 4.0?”

**Trả lời ngắn:** Dạ, MovieLens dùng thang nửa sao nên 3.5 là mốc trung tính-tích cực tự nhiên. Ngưỡng 4.0 sẽ cắt mất một lượng lớn tương tác tích cực nhẹ và làm dữ liệu vốn đã thưa càng thưa hơn, đặc biệt trên Amazon Books. Ngưỡng này được áp dụng thống nhất cho mọi mô hình và mọi dataset.

---

### B7. “Chiều embedding 64 có quá nhỏ không? Sao không thử 128 hay 256?”

**Trả lời ngắn:** Dạ, 64 là cấu hình chuẩn trong các công trình MF và LightGCN ở quy mô MovieLens, và phù hợp với VRAM của GPU laptop mà em sử dụng. Em chưa quét đầy đủ theo chiều embedding. Em lưu ý rằng W chiếu từ 384 xuống 64, nên nếu tăng chiều cộng tác thì phần semantic sẽ mất ít thông tin hơn — đây là một thí nghiệm đáng làm và em ghi vào future work.

---

### B8. “Frozen encoder có phải là điểm yếu không? Fine-tune sẽ tốt hơn chứ?”

**Trả lời ngắn:** Dạ, fine-tune có thể cải thiện ranking quality, nhưng trong thiết kế này nó tạo ra một mâu thuẫn cụ thể: cùng một không gian embedding đang được dùng cho ba việc — rank, retrieve evidence cho RAG, và bắc cầu sách–phim. Nếu fine-tune theo ranking signal của một domain, không gian đó bị kéo lệch và **cross-domain bridge sẽ hỏng**, vì hai miền không còn nằm chung một geometry nữa. Frozen encoder là cái giá em trả để giữ tính nhất quán ba nhiệm vụ.

**Chi tiết bổ sung:** Hướng dung hòa trong future work là dùng LoRA với ràng buộc giữ khoảng cách trong không gian gốc, hoặc fine-tune một adapter riêng cho nhánh rank và giữ nguyên encoder gốc cho RAG và cross-domain.

---

### B9. “Với LightGCN thì em inject semantic ở đâu?”

**Trả lời ngắn:** Dạ, em tiêm vào embedding ego ở layer 0, tức trước khi propagate: `e_item⁰ = q + σ(α)·W·e`. Nhờ vậy content signal được propagate qua đồ thị chứ không chỉ cộng ở cuối. Em cũng xử lý riêng trường hợp item cô lập: cold item không có cạnh nên nếu chuẩn hóa bình thường sẽ bị pha loãng về 0, em giữ lại ego embedding cho chúng.

---

# NHÓM C — EVALUATION PROTOCOL
*(Nhóm dễ bị bắt lỗi nhất. Phải trả lời thật rõ.)*

### C1. “Cold HR@10 = 0.638 là con số rất cao. Có phải đánh giá quá dễ không?”

**Trả lời ngắn:** Dạ, em xin làm rõ ngay để không có hiểu nhầm. Đây **không phải** hit rate trên toàn catalogue. Đây là hit rate khi rank **trong cold candidate set**, tức khoảng 365 item trên MovieLens small. Con số này đo năng lực **phân biệt giữa các cold item với nhau**, chứ không phải năng lực cạnh tranh với toàn bộ catalogue. Em đã ghi rõ điều này trong chương thực nghiệm và nhắc lại trên slide protocol.

**Chi tiết bổ sung:** Lý do phải làm vậy: nếu bắt cold item cạnh tranh với vài nghìn warm item, hầu như mọi mô hình đều cho metric xấp xỉ 0 và ta không phân biệt được mô hình nào tốt hơn — bài toán mất tính diagnostic. Đây là cách làm phổ biến trong các nghiên cứu cold-start. Em **có** tính cả metric full-catalog và để trong phụ lục như số liệu diagnostic.

**Bẫy cần tránh:** Tuyệt đối không để hội đồng hiểu 0.638 là hit rate toàn catalogue. Nếu lỡ hiểu nhầm, phải đính chính ngay.

---

### C2. “Vậy con số cold của em có so sánh được với các bài báo khác không?”

**Trả lời ngắn:** Dạ, **không so sánh trực tiếp được** nếu bài báo đó dùng protocol khác, và em đã ghi điều này trong phần threats to validity. Giá trị của bảng kết quả nằm ở **so sánh nội bộ**: mọi mô hình trong luận văn đều chạy cùng một split, cùng một candidate set, cùng seed. Nên kết luận “MF+Sem cải thiện cold so với MF” là vững, còn kết luận “0.638 tốt hơn con số X trong bài báo Y” thì em không đưa ra.

---

### C3. “100 negative là quá ít. Sao không đánh giá full-ranking?”

**Trả lời ngắn:** Dạ, em theo chuẩn 100-negative của He và cộng sự năm 2017, là protocol được dùng rộng rãi cho NCF và các công trình kế thừa, nên kết quả dễ đối chiếu về mặt phương pháp. Em cũng biết phê bình của Krichene và Rendle năm 2020 rằng sampled metrics có thể không nhất quán với full-ranking. Vì vậy em **có** chạy full-catalog và để trong phụ lục làm số liệu diagnostic, đồng thời ghi rõ hạn chế này.

**Chi tiết bổ sung:** Điểm quan trọng là thứ hạng tương đối giữa các mô hình trong bảng của em được giữ nhất quán vì tất cả dùng chung một bộ negative sinh từ cùng seed.

---

### C4. “Cold-start của em là item cold-start. Còn user cold-start thì sao?”

**Trả lời ngắn:** Dạ, đúng ạ, luận văn em tập trung vào **item cold-start** và em đã phát biểu rõ phạm vi này. Lý do là catalogue phim và sách liên tục có sản phẩm mới, và đó là kịch bản mà content giúp được nhiều nhất. User cold-start là bài toán khác về bản chất: content của item không giải quyết được việc thiếu user profile, cần onboarding hoặc thông tin nhân khẩu học. Em chưa thực nghiệm và ghi vào phạm vi hạn chế.

**Chi tiết bổ sung:** Nếu hội đồng quan tâm: hệ demo có xử lý người dùng mới ở mức thực dụng — người dùng chọn một vài item yêu thích, hệ thống dựng semantic profile từ các item đó rồi retrieve theo cosine. Nhưng đó là tính năng hệ thống, em không tính là đóng góp khoa học vì chưa đánh giá định lượng.

---

### C5. “Em chọn 10% item làm cold ngẫu nhiên. Item phổ biến bị loại có làm sai lệch kết quả không?”

**Trả lời ngắn:** Dạ, em chọn ngẫu nhiên đồng đều nên trong cold set có cả item phổ biến lẫn item ít phổ biến, và đây là điểm khác so với thực tế — trong thực tế item mới thường là item chưa ai biết. Em dùng cùng một seed và cùng một tập cold cho **tất cả** các mô hình, nên so sánh giữa các mô hình vẫn công bằng. Em chưa chạy biến thể chọn cold theo mức phổ biến, đây là hạn chế em ghi nhận.

---

### C6. “Em có chạy nhiều seed và báo cáo độ lệch chuẩn không?”

**Trả lời ngắn:** Dạ, các kết quả chính em báo cáo ở seed 42 cố định, và em **chưa** chạy đủ nhiều seed để báo cáo khoảng tin cậy. Em thừa nhận đây là hạn chế về mặt thống kê. Điều em có thể khẳng định là khoảng cách ở cold rất lớn — 0.146 lên 0.638 trên ML-small, 0.278 lên 0.614 trên ML-1M, 0.239 lên 0.594 trên Books — và xu hướng này lặp lại nhất quán trên cả **ba** dataset độc lập, nên khó có khả năng là do nhiễu seed.

**Bẫy cần tránh:** Đừng nói “kết quả có ý nghĩa thống kê” khi chưa chạy statistical test.

---

### C7. “Với BERT4Rec, em chọn checkpoint bằng cách nào? Có bị rò rỉ dữ liệu test không?”

**Trả lời ngắn:** Dạ, không ạ. Em tách một tập validation từ **trong tập train**: giữ lại item cuối cùng của mỗi training sequence, rồi dùng HR@10 với 100 negative trên tập đó làm tín hiệu early stopping. Tập test leave-one-out chính thức **không** được chạm vào trong quá trình chọn checkpoint. Đến bước đánh giá cuối cùng, em mới dùng lại toàn bộ lịch sử train đầy đủ, đúng như các mô hình khác.

**Chi tiết bổ sung:** Em cũng đặt `min_epochs` = 30 trước khi bắt đầu đếm patience, vì huấn luyện Cloze có giai đoạn đầu chưa ổn định và early stopping quá sớm sẽ đánh giá thấp BERT4Rec một cách không công bằng. Em muốn baseline này được huấn luyện **tử tế nhất có thể**, vì nếu baseline yếu thì kết luận của em cũng mất giá trị.

---

# NHÓM D — BASELINE

### D1. “Tại sao không so sánh với UltraGCN, SimGCL, SimpleX?”

**Trả lời ngắn:** Dạ, em có cân nhắc và đã trình bày lý do trong phần lựa chọn baseline. Các mô hình đó cải tiến quá trình học collaborative trên **đồ thị dày** — bằng loss tốt hơn, contrastive learning, hay xấp xỉ propagate. Nhưng cold item trong thiết lập của em **không có bất kỳ cạnh nào**, nên dù graph model mạnh đến đâu cũng không có gì để propagate. Chúng sẽ cải thiện cột warm nhưng không thay đổi kết luận cốt lõi của luận văn, vốn là so sánh **có content** và **không có content** ở cold-start.

**Chi tiết bổ sung:** Bằng chứng thực nghiệm ủng hộ lập luận này nằm ngay trong bảng của em: BERT4Rec là mô hình rất mạnh, đạt warm HR 0.785 trên ML-1M, nhưng cold chỉ 0.223 — không hơn MF thuần là bao. Sức mạnh modeling collaborative không chuyển hóa thành năng lực cold-start.

**Bẫy cần tránh:** Đừng nói “không kịp thời gian”. Phải nói lý do khoa học.

---

### D2. “Sao không so với P5, TALLRec, hoặc các LLM sinh trực tiếp?”

**Trả lời ngắn:** Dạ, vì đó là một **ranking paradigm khác** và serving budget khác hẳn. P5 đưa toàn bộ bài toán về sinh văn bản, còn thiết kế của em là encoder cộng RAG, giữ collaborative filtering làm ranker. So sánh trực tiếp mà không căn chỉnh protocol và không tính inference cost sẽ dẫn tới kết luận sai lệch. Em có thảo luận định tính về dòng này trong chương tổng quan.

---

### D3. “BERT4Rec thắng em ở warm trên ML-1M với 0.785 so với 0.588. Vậy mô hình của em có còn giá trị không?”

**Trả lời ngắn:** Dạ, em xin trả lời thẳng: có, và em chủ động báo cáo con số đó chứ không giấu. Hai mô hình tối ưu cho hai tình huống khác nhau. BERT4Rec khai thác **cấu trúc tuần tự** của log dày nên rất mạnh ở warm. Nhưng ở cold, chính BERT4Rec chỉ đạt 0.223 còn MF+Sem đạt 0.614 — gấp gần ba lần. Đóng góp của luận văn nằm ở cột cold, và em đã phát biểu phạm vi đó rõ ràng chứ không tuyên bố vượt trội toàn diện.

**Chi tiết bổ sung:** Kết luận thực dụng em rút ra: nếu hệ thống chỉ cần tối ưu warm trên log dày, nên chọn sequential model. Nếu hệ thống cần xử lý catalogue liên tục có item mới trong **một** stack duy nhất, MF+Sem là lựa chọn phù hợp hơn. Hướng hiển nhiên tiếp theo — và em ghi trong future work — là kết hợp cả hai: dùng sequential encoder làm nền và tiêm gated semantic feature vào embedding item của nó.

---

### D4. “Trên ML-small, BERT4Rec có warm NDCG@10 = 0.413 cao hơn MF+Sem 0.389. Sao slide của em lại nói MF+Sem nhỉnh hơn?”

**Trả lời ngắn:** Dạ, thầy/cô nhận xét chính xác ạ. Trên ML-small, MF+Sem nhỉnh hơn ở **HR@10** với 0.669 so với 0.644, nhưng BERT4Rec lại cao hơn ở **NDCG@10** với 0.413 so với 0.389. Nghĩa là BERT4Rec rank item đúng ở vị trí **cao hơn trong top-10** khi nó trúng, còn MF+Sem thì **trúng thường xuyên hơn**. Em xin diễn đạt chính xác lại: ở warm trên ML-small hai mô hình là **tương đương, mỗi mô hình thắng một metric**, chứ không nên nói MF+Sem thắng.

**Chi tiết bổ sung:** Điều này càng củng cố thông điệp của em: khác biệt thật sự và nhất quán nằm ở cột cold — 0.638 so với 0.208 — chứ không phải ở warm.

**Bẫy cần tránh:** Đừng chống chế. Đây là câu nên **thừa nhận ngay**. Slide 15 đã có ghi chú công bố sẵn chi tiết NDCG này, nên tốt nhất là **chủ động nói ra khi trình bày** để hội đồng không phải hỏi.

---

### D5. “Tại sao LightGCN lại kém hơn MF? Có phải em cài sai không?”

**Trả lời ngắn:** Dạ, đây là một kết quả em cũng thấy bất thường và đã ghi vào phần threats to validity. Em có hai giả thuyết. Thứ nhất, sau khi gỡ toàn bộ cạnh của 10% cold item, đồ thị trở nên thưa hơn đáng kể, mà LightGCN phụ thuộc nhiều vào edge density để propagate. Thứ hai, em chuyển nguyên hyperparameter từ cấu hình MF sang mà chưa tinh chỉnh riêng cho LightGCN — đặc biệt là số propagation layer và hệ số regularization.

**Chi tiết bổ sung:** Em không tuyên bố “LightGCN kém hơn MF nói chung” — em chỉ báo cáo rằng **trong thiết lập cụ thể này**, LightGCN chưa đạt được kết quả tương xứng, và em coi nó là một họ baseline chứ không phải mô hình sản xuất. Một điểm đáng chú ý là semantic fusion vẫn giúp LightGCN rất nhiều ở cold trên ML-1M: từ 0.188 lên 0.568. Nghĩa là **cơ chế fusion vẫn hiệu quả** dù nền CF yếu.

---

### D6. “SASRec của em chỉ đạt warm 0.461 trên ML-small, thấp hơn cả MF. Có phải huấn luyện chưa tốt?”

**Trả lời ngắn:** Dạ, có khả năng ạ, và em xin thừa nhận. SASRec cần interaction sequence đủ dài để phát huy, mà ML-small chỉ có 610 người dùng nên số training sequence rất ít. Trên ML-1M với 6040 người dùng, SASRec cải thiện lên 0.535 và vượt MF — đúng theo kỳ vọng. Ngoài ra, SASRec của em dùng BPR một negative và early stopping theo training loss, trong khi BERT4Rec em đã nâng cấp lên early stopping theo HR@10 trên validation. Đây là một điểm chưa đồng đều giữa hai baseline mà em ghi nhận là hạn chế.

**Bẫy cần tránh:** Đừng nói “SASRec vốn yếu”. Nói là **thiết lập của em chưa tối ưu cho SASRec**.

---

### D7. “Semantic-only đạt cold 0.438 trên ML-small, khá gần MF+Sem 0.638. Vậy phần CF đóng góp bao nhiêu?”

**Trả lời ngắn:** Dạ, khoảng cách 0.638 so với 0.438 cho thấy phần CF vẫn đóng góp đáng kể ngay cả ở cold — vì user embedding vẫn được học từ dữ liệu warm và giúp cá nhân hóa việc ranking các cold item. Nhưng evidence thuyết phục nhất nằm ở cột warm: trên Amazon Books, semantic-only chỉ đạt warm 0.069 trong khi MF+Sem đạt 0.497. Nghĩa là nếu bỏ collaborative filtering, hệ thống mất gần như toàn bộ năng lực warm — content một mình là không đủ.

---

# NHÓM E — EXPLAINABILITY & RAG

### E1. “Lexical faithfulness chỉ là đếm từ trùng. Metric này có ý nghĩa gì?”

**Trả lời ngắn:** Dạ, thầy/cô nói đúng và em đã ghi rõ hạn chế đó trong luận văn. Lexical faithfulness chỉ đo mức phủ từ vựng, nó phát hiện được việc **bịa thông tin ngoài evidence**, nhưng không đo được tính hữu ích hay tính mạch lạc. Chính vì vậy em đã bổ sung hai metric nữa: ROUGE-L đo mức trùng theo chuỗi con chung dài nhất, tức có tính đến thứ tự từ; và BERTScore đo semantic similarity ở mức embedding, nên bắt được cả trường hợp diễn đạt khác từ nhưng cùng nghĩa. Ba metric lần lượt là 0.72, 0.44 và 0.84.

**Chi tiết bổ sung:** Em vẫn khẳng định cả ba đều là **proxy tự động**, không thay thế được human evaluation. Đó là hạn chế lớn nhất của phần này và em ghi rõ trong future work.

---

### E2. “Nếu template thường thắng GPT-2 thì phần LLM có tác dụng gì? Có cần RAG không?”

**Trả lời ngắn:** Dạ, em xin phân tách hai thành phần. Phần **retrieval** — tức RAG — là thiết yếu và luôn hoạt động: nó chọn ra evidence nào được đưa vào explanation, và chính nó quyết định content. Phần **generation** bằng GPT-2 là tùy chọn, và trong demo nó thường bị filter từ chối. Em thiết kế filter đó có chủ đích: một generator nhỏ chạy offline dễ trôi khỏi evidence, nên em ưu tiên tính groundedness hơn fluency.

**Chi tiết bổ sung:** Nói cách khác, đóng góp về explainability của em nằm ở **kiến trúc grounded có kiểm chứng được**, chứ không phải ở chất lượng của generator. Nếu thay GPT-2 bằng một mô hình mạnh hơn có citation constraint, tỉ lệ chấp nhận câu sinh sẽ tăng mà không cần đổi kiến trúc — đó là hướng phát triển em ghi trong luận văn.

**Bẫy cần tránh:** Đừng nói “GPT-2 không hoạt động”. Nói là “filter của em từ chối khi không đạt ngưỡng groundedness”.

---

### E3. “Giải thích của em là post-hoc. Nó có phản ánh đúng lý do mô hình đưa ra gợi ý không?”

**Trả lời ngắn:** Dạ, đây là câu hỏi rất đúng trọng tâm và em xin trả lời trung thực: explanation của em là **post-hoc**, sinh sau khi đã có ranking, và **không phải** là diễn giải trực tiếp cơ chế nội tại của mô hình. Em không tuyên bố nó là faithful theo nghĩa của interpretability nghiêm ngặt.

**Chi tiết bổ sung:** Tuy nhiên có một liên hệ thực chất chứ không hoàn toàn tách rời: evidence được retrieve bằng **chính encoder MiniLM** đã tham gia vào việc tính điểm qua thành phần `σ(α)W e`. Nên khi item được rank cao một phần nhờ độ semantic similarity, thì evidence retrieve được cũng phản ánh chính semantic similarity đó. Đây là điểm khác so với các hệ thống gắn một explanation module hoàn toàn độc lập lên trên một black-box ranker.

---

### E4. “Em nói giải thích tăng niềm tin người dùng. Có evidence nào không?”

**Trả lời ngắn:** Dạ, em **không có** evidence thực nghiệm cho tuyên bố đó và em không đưa nó vào phần kết quả. Em chỉ nêu ở phần động lực dựa trên tài liệu tham khảo về explainable recommendation. Trong luận văn, tuyên bố duy nhất em đưa ra dựa trên số liệu là: explanation đạt mức **groundedness đo được** theo ba metric tự động. Việc tăng niềm tin cần human evaluation, và đó là hướng phát triển.

**Bẫy cần tránh:** Đây là câu bẫy. Nếu trả lời “vâng, giải thích chắc chắn tăng niềm tin” là tự nhận một claim không có số liệu.

---

### E5. “Tại sao dùng GPT-2 mà không dùng Llama hay Mistral?”

**Trả lời ngắn:** Dạ, vì ràng buộc phần cứng — em chạy toàn bộ trên GPU laptop và cần hệ demo phản hồi thời gian thực. GPT-2 đủ nhỏ để sinh nhanh và tái lập được. Em cũng lưu ý generator là thành phần **thay thế được**: kiến trúc RAG và groundedness filter không đổi khi ta đổi generator.

---

### E7. “Có giải pháp nào đo độ trung thực ngữ nghĩa, không chỉ từ vựng, mà vẫn đủ nhanh khi phục vụ?”

**Trả lời ngắn:** Dạ, có ạ — và em đã viết thành một mục future work riêng. BERTScore **không** đưa lên đường serving vì nó load thêm một encoder. Phương án khả thi: **tái sử dụng MiniLM đã nằm trên GPU** để encode câu explanation (1–2 câu) rồi lấy cosine với vector trung bình của evidence đã cache lúc build FAISS. Đó là semantic similarity thật, bắt được paraphrase, và chỉ tốn vài millisecond — cùng encoder đã trả phí cho ranking/RAG. BERTScore/ROUGE chạy offline trên sample log. NLI nhỏ (MiniLM-NLI, INT8) chỉ dùng khi cosine thấp, hoặc chạy bất đồng bộ để audit, không chặn response. Template vẫn là lối thoát an toàn như hiện tại.

**Chi tiết bổ sung:** Human rating vẫn là gold standard; cosine MiniLM không thay thế được. Nguyên tắc: metric ngữ nghĩa nằm trên encoder đã trả phí; metric nặng để offline; template khi không chắc.

---

### E6. “ROUGE-L = 0.44 là cao hay thấp?”

**Trả lời ngắn:** Dạ, con số này cần đọc theo ngữ cảnh. Ở đây tham chiếu là **các evidence chunk đã retrieve**, chứ không phải explanation do người viết. Nên 0.44 nghĩa là explanation chia sẻ khoảng 44% chuỗi con chung với evidence — mức trùng đủ để xác nhận nó bám nguồn, nhưng không phải sao chép nguyên văn, vì nếu sao chép thì con số sẽ tiến gần 1. Em cho rằng metric này nên được đọc như một **kiểm tra grounding**, không phải metric chất lượng ngôn ngữ tuyệt đối.

---

# NHÓM F — CROSS-DOMAIN

### F1. “Không có shared users thì gọi là cross-domain recommendation có đúng không?”

**Trả lời ngắn:** Dạ, em đồng ý là gọi “cross-domain recommendation” theo nghĩa chuẩn sẽ không chính xác, và trong luận văn em đã đổi cách gọi thành **cross-domain semantic retrieval case study**. MovieLens và Amazon Books không có tài khoản trùng nhau nên không thể thiết lập bài toán supervised CDR. Cái em chứng minh được là: một không gian MiniLM dùng chung cho phép retrieve item cùng theme giữa hai domain, đo được ở mức HR@10 ≈ 0.673 dưới pseudo-label.

---

### F2. “Pseudo-label dựa trên từ khóa và Jaccard ≥ 0.04 nghe khá lỏng. Kết quả có đáng tin không?”

**Trả lời ngắn:** Dạ, em thừa nhận pseudo-label có nhiễu và đã ghi rõ trong threats to validity. Ngưỡng Jaccard 0.04 là thấp, nên metric này nên được hiểu là **giới hạn trên lạc quan**, không phải kết quả CDR. Em giữ nó trong luận văn vì nó vẫn cung cấp một tín hiệu định lượng bên cạnh phân tích định tính, và em nói rõ nó là case study.

**Chi tiết bổ sung:** Cách kiểm chứng chặt chẽ hơn sẽ cần một dataset có shared users — ví dụ Amazon multi-category — hoặc một bộ ground truth do người gán nhãn. Đây là hướng phát triển em ghi nhận.

---

# NHÓM G — TRIỂN KHAI & MỞ RỘNG

### G1. “Hệ thống của em có scale được lên hàng triệu item không?”

**Trả lời ngắn:** Dạ, phần chi phí thêm vào của thiết kế này khá nhẹ. Encoder chỉ chạy **một lần** cho mỗi item rồi cache vector 384 chiều, nên inference cost online gần như bằng không. Phép fusion chỉ là một phép nhân ma trận 384×64 cộng vào item embedding, hoàn toàn có thể precompute theo batch. Nút thắt thực sự vẫn là bản thân mô hình collaborative filtering và bước top-K retrieval, mà cả hai đều có giải pháp trưởng thành như ANN index.

**Chi tiết bổ sung:** Phần RAG chỉ chạy cho top-K item đã được chọn, thường là 10, nên không tỉ lệ với kích thước catalogue. FAISS index thì scale được lên hàng triệu vector. Em chưa thực nghiệm ở quy mô đó nên không khẳng định con số cụ thể về latency.

---

### G2. “Khi item mới xuất hiện, hệ thống cần retrain không?”

**Trả lời ngắn:** Dạ, **không cần retrain**, và đây là ưu điểm thực tiễn quan trọng nhất của thiết kế. Item mới chỉ cần đi qua encoder để lấy semantic embedding, rồi ma trận W và gate đã học sẵn sẽ chiếu nó vào không gian CF. Item đó lập tức có representation dùng được và có thể được rank ngay. Phần `q_i` của nó vẫn là khởi tạo ngẫu nhiên và sẽ được học dần khi có tương tác thật.

---

### G3. “Nếu metadata sai hoặc thiếu thì sao?”

**Trả lời ngắn:** Dạ, hệ thống sẽ suy giảm về phía CF thuần đối với item đó, vì semantic embedding trở nên vô nghĩa và không mang tín hiệu hữu ích. Với warm item thì hầu như không ảnh hưởng vì `q_i` đã đủ mạnh. Với cold item thiếu metadata thì hệ thống thực sự không có gì để dựa vào — đây là giới hạn nội tại của mọi phương pháp content-based. Thực nghiệm trên Amazon Books là một phép thử gần với tình huống này: văn bản nhiễu vì lấy từ review, nhưng cold vẫn cải thiện từ 0.239 lên 0.594.

---

### G4. “Có nguy cơ filter bubble không, khi semantic fusion đẩy các item cùng theme lên?”

**Trả lời ngắn:** Dạ, có ạ, đây là một rủi ro hợp lý và em chưa đo. Việc thêm content similarity về nguyên tắc có thể làm giảm diversity của danh sách recommendation. Em **chưa** báo cáo các metric như coverage, intra-list diversity hay novelty, nên em không thể khẳng định mức độ ảnh hưởng. Đây là một hạn chế em ghi nhận và là metric nên bổ sung.

**Chi tiết bổ sung:** Có một lập luận ngược chiều đáng cân nhắc: chính vì fusion giúp cold item được rank, hệ thống có thể **giảm** popularity bias so với CF thuần vốn luôn ưu ái item nhiều tương tác. Nhưng đây là giả thuyết, em chưa đo.

---

### G5. “Thời gian huấn luyện và tài nguyên là bao nhiêu?”

**Trả lời ngắn:** Dạ, toàn bộ thực nghiệm chạy trên một GPU laptop. MF và MF+Sem huấn luyện trong khoảng vài chục phút cho 80 epoch trên MovieLens. BERT4Rec là mô hình tốn kém nhất do phải chạy validation HR@10 sau mỗi epoch. Em có bật AMP cho MF, còn LightGCN thì tắt vì dùng `sparse.mm`. Toàn bộ lệnh chạy và hyperparameter đều nằm trong phụ lục tái lập của luận văn.

---

# NHÓM H — CÂU HỎI THÁCH THỨC TRỰC DIỆN

### H1. “Em có nghĩ kết quả cold-start của em quá đẹp đến mức đáng nghi không?”

**Trả lời ngắn:** Dạ, em hiểu vì sao con số 0.638 gây ấn tượng như vậy, và em xin giải thích cơ chế để Hội đồng thấy nó hợp lý chứ không bất thường. Nhớ rằng đây là rank trong cold candidate set khoảng 365 item. MF thuần chỉ đạt 0.146 — gần với mức ngẫu nhiên, đúng như kỳ vọng vì các item này có embedding chưa được train. MF+Sem đạt 0.638 vì nó có **thông tin thật** về các item đó: genre, tiêu đề, mô tả. Bước nhảy lớn là vì baseline gần như không có tín hiệu, chứ không phải vì mô hình của em siêu việt.

**Chi tiết bổ sung:** Kiểm chứng chéo: mô hình semantic-only đạt cold 0.438 mà không dùng gì ngoài content. Điều đó xác nhận rằng phần lớn tín hiệu cold đến từ content, và con số của MF+Sem nằm đúng trong khoảng hợp lý.

---

### H2. “Nếu em phải chỉ ra điểm yếu lớn nhất của luận văn, đó là gì?”

**Trả lời ngắn:** Dạ, em cho rằng điểm yếu lớn nhất là **phần đánh giá explanation chưa có human evaluation**. Em đã bổ sung ba metric tự động, nhưng cả ba đều đo mức trùng với evidence chứ không đo tính hữu ích cảm nhận. Trong khi đó, một trong hai mục tiêu chính của luận văn là explainability. Nên phần này hiện đang được chống đỡ bằng proxy chứ chưa được kiểm chứng bằng human evaluation.

**Chi tiết bổ sung:** Điểm yếu thứ hai là thiếu statistical test nhiều seed. Điểm yếu thứ ba là kết quả LightGCN chưa được tinh chỉnh đúng mức.

**Bẫy cần tránh:** Đừng trả lời “luận văn em không có điểm yếu nào đáng kể”. Đừng chọn một điểm yếu vụn vặt để né. Chọn một điểm yếu **thật**, hội đồng sẽ đánh giá cao.

---

### H3. “Nếu có thêm sáu tháng, em sẽ làm gì trước tiên?”

**Trả lời ngắn:** Dạ, em sẽ ưu tiên hai việc theo thứ tự. Thứ nhất là **kết hợp sequential model với gated semantic fusion** — tức tiêm semantic feature vào embedding item của BERT4Rec. Thứ hai là **đo semantic faithfulness trên đường serving bằng cosine MiniLM đã cache**, cộng human evaluation trên mẫu — để bịt lỗ hổng explanation mà không tăng latency xếp hạng.

---

### H4. “Kết quả của em có tái lập được không? Nếu hội đồng chạy lại thì có ra đúng số này không?”

**Trả lời ngắn:** Dạ, có ạ. Toàn bộ mã nguồn, checkpoint và file kết quả JSON đều nằm trong repository. Seed cố định là 42, hyperparameter nằm trong `config.py`, và phụ lục luận văn có đầy đủ lệnh chạy cho từng thí nghiệm. Mọi con số trong bảng đều truy ngược được về một file JSON cụ thể trong thư mục `output/results/`.

---

### H5. “Em có dùng AI để viết luận văn hoặc code không?”

**Trả lời ngắn:** Dạ, em có sử dụng công cụ hỗ trợ trong quá trình viết mã và biên tập văn bản, nhưng toàn bộ thiết kế thực nghiệm, lựa chọn protocol đánh giá, phân tích kết quả và các kết luận khoa học là do em thực hiện và chịu trách nhiệm. Em nắm được từng dòng trong phần cốt lõi và sẵn sàng giải thích bất kỳ chi tiết nào Hội đồng muốn kiểm tra.

*(Trả lời trung thực, ngắn gọn, tự tin. Sau đó sẵn sàng bị hỏi chi tiết code — xem nhóm B.)*

---

# NHÓM I — CÂU HỎI VỀ HÌNH THỨC LUẬN VĂN

### I1. “Bảng kết quả của em có bao nhiêu số liệu là chạy thật?”

**Trả lời ngắn:** Dạ, **toàn bộ**. Mỗi dòng trong mỗi bảng đều tương ứng với một file JSON trong `output/results/`. Em cũng đã loại bỏ toàn bộ số liệu từ các bản demo cũ không đạt chuẩn, và ghi chú rõ trong tài liệu nội bộ những con số nào **không được** trích dẫn.

---

### I2. “Tại sao chọn ba dataset này?”

**Trả lời ngắn:** Dạ, ba tập phục vụ ba mục đích khác nhau. MovieLens small là benchmark chính, đủ nhỏ để chạy đầy đủ mọi ablation. MovieLens 1M kiểm tra tính bền vững khi quy mô người dùng tăng một bậc — và chính tập này cho em kết quả quan trọng về BERT4Rec. Amazon Books là stress-test về chất lượng văn bản: metadata nhiễu vì lấy từ review, để xem semantic fusion còn hiệu quả không.

**Chi tiết bổ sung:** Chương Datasets của luận văn mô tả từng file (`ratings.csv`/`movies.csv`, `.dat` của 1M, JSONL Amazon), từng trường, cách ghép $t_i$, lọc tần suất, leave-one-out, và cách gỡ 10% item cold.

---

### I2b. “Luận văn còn mỏng / chưa có cơ sở lý thuyết công thức?”

**Trả lời ngắn:** Dạ, bản chỉnh sửa đã tách **Chương Datasets** (schema, field, pipeline) và thêm mục **Theoretical foundations** — inner product, chiếu $W$, residual, sigmoid gate, BPR, chuẩn hóa LightGCN, cosine/FAISS — kèm phụ lục glossary. Ý nghĩa từng phép toán được viết ngay dưới công thức, không chỉ liệt kê.

---

### I3. “Phần tổng quan tài liệu của em có cập nhật các công trình 2024–2025 không?”

**Trả lời ngắn:** Dạ, em có bao phủ các dòng chính gồm collaborative filtering cổ điển, hybrid có content, sequential model, và dòng LLM cho recommender system. Nếu Hội đồng có công trình cụ thể nào cho là thiếu, em xin ghi nhận để bổ sung trong bản chỉnh sửa cuối.

*(Nếu bị hỏi tên một bài cụ thể mà chưa đọc: “Dạ, bài đó em chưa đọc kỹ. Em xin ghi lại và bổ sung ạ.” — không bịa.)*

---

# BẢNG PHẢN XẠ NHANH

| Khi nghe từ khóa | Câu chốt phải nói ngay |
|---|---|
| “cold HR cao quá” | “Đây là hit rate **trong cold candidate set**, không phải toàn catalogue.” |
| “gating không mới” | “Em đồng ý. Đóng góp là **gói tích hợp + protocol đánh giá**, không phải công thức.” |
| “BERT4Rec thắng” | “Đúng ở **warm trên log dày**. Ở cold thì 0.223 so với 0.614 của em.” |
| “ungated tốt hơn” | “Đúng ở cold. Em chọn gated vì **kiểm soát được**, và em báo cáo cả hai.” |
| “template thắng GPT-2” | “Đó là **thiết kế có chủ đích** — ưu tiên groundedness hơn fluency.” |
| “cross-domain” | “Em gọi đúng tên là **semantic retrieval case study**, không phải supervised CDR.” |
| “giải thích tăng niềm tin?” | “Em **không** claim điều đó — chưa có human evaluation.” |
| “có ý nghĩa thống kê?” | “Em **chưa** chạy đa seed. Nhưng xu hướng nhất quán trên cả ba dataset.” |
| Không biết | “Dạ, phần này em chưa thực nghiệm nên chưa có số liệu. Em xin ghi nhận.” |

---

# DANH SÁCH “TUYỆT ĐỐI KHÔNG NÓI”

1. ❌ “Mô hình của em tốt nhất” → ✅ “Tốt nhất **ở cold-start trong thiết lập này**.”
2. ❌ “Cải thiện 142.8%” (số cũ từ demo giả) → ✅ Chỉ dùng số trong `THESIS_NOTES.md`.
3. ❌ “Faithfulness 0.95” (file toy cũ) → ✅ 0.72.
4. ❌ “Gating là đóng góp mới của em.”
5. ❌ “Cross-domain recommendation” → ✅ “semantic retrieval case study”.
6. ❌ “Kết quả có ý nghĩa thống kê.”
7. ❌ “Giải thích của em là faithful theo nghĩa interpretability.”
8. ❌ “Em không kịp thời gian nên không chạy baseline đó.” → ✅ Nêu lý do khoa học.
9. ❌ So sánh trực tiếp số của em với số trong bài báo khác protocol.
10. ❌ Im lặng hoặc lảng tránh khi không biết → ✅ Thừa nhận thẳng và ghi nhận.
