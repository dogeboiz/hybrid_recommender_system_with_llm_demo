# Code walkthrough — những file phải nắm khi bảo vệ

Tài liệu này xếp source code theo **mức độ quan trọng khi bị hội đồng hỏi**, không theo thứ tự thư mục.
Dùng kèm [`DEFENSE_QA.md`](DEFENSE_QA.md) — nhóm B (phương pháp) và nhóm C (protocol) đều hỏi thẳng vào code ở Tier 1.

Quy ước thuật ngữ giữ nguyên tiếng Anh như các tài liệu bảo vệ khác.

---

## 0. Bản đồ nhanh

| Tier | File | Vai trò | Bắt buộc thuộc? |
|------|------|---------|:---:|
| **1** | `models/matrix_factorization.py` | Công thức gated semantic fusion + BPR loss + LightGCN | ✅ |
| **1** | `utils/evaluation.py` | Dual evaluation protocol (warm 100-neg / cold candidate set) | ✅ |
| **1** | `data_processing/splits.py` | Cách tạo item cold-start | ✅ |
| **1** | `models/hybrid_recommender.py` | Orchestrator: training loop, inference, save/load | ✅ |
| **2** | `rag/explanation_generator.py` | FAISS retrieval + groundedness filter + fallback template | ✅ |
| **2** | `utils/explanation_metrics.py` | ROUGE-L / BERTScore | ✅ |
| **2** | `models/bert4rec.py` + `scripts/train_eval_bert4rec.py` | Sequential baseline mạnh nhất | ✅ |
| **2** | `models/sasrec.py` + `scripts/train_eval_sasrec.py` | Sequential baseline thứ hai | ⭕ |
| **2** | `models/llm_semantic_bridge.py` | Frozen encoder + semantic bridge + semantic-only baseline | ⭕ |
| **3** | `train/train_hybrid.py` | Chạy toàn bộ baseline trên cùng protocol | ⭕ |
| **3** | `config.py` | Toàn bộ hyperparameter | ✅ (số) |
| **3** | `app/streamlit_app.py`, `app/service.py` | Demo CineBridge | ❌ |

Các file **không** cần nhắc tới: `demo_visualize.py`, `run_model_visualize.py`, `examples/*`,
`scripts/download_*.py`, `scripts/reeval_*.py` (tiện ích, không mang claim khoa học).

---

## 1. Luồng chạy end-to-end

```
data_processing/movie_data.py      đọc ratings + metadata, map id về 0..N-1
        │
        ▼
data_processing/splits.py          leave-one-out  →  mark_cold_start_items (gỡ edge 10% item)
        │                                              trả về (train_df, test_df, cold_items)
        ▼
models/llm_semantic_bridge.py      encode metadata bằng frozen MiniLM  →  ma trận [n_items, 384]
        │
        ▼
models/matrix_factorization.py     set_item_semantic() nạp ma trận vào buffer
        │                          item_vectors() = q + σ(α)·W·e
        ▼
models/hybrid_recommender.py       train_bpr(): multi-negative BPR, AMP, early stopping
        │
        ▼
utils/evaluation.py                evaluate_all_modes() → {all, warm, cold}
        │
        ▼
rag/explanation_generator.py       FAISS retrieve → GPT-2 (có filter) → fallback template
        │
        ▼
utils/explanation_metrics.py       faithfulness / ROUGE-L / BERTScore
```

---

# TIER 1 — Phải giải thích được từng dòng

## 1.1 `models/matrix_factorization.py` — trái tim của luận văn

### Khai báo gate

```50:58:models/matrix_factorization.py
        if use_semantic:
            self.semantic_proj = nn.Linear(semantic_dim, embedding_dim, bias=False)
            nn.init.xavier_uniform_(self.semantic_proj.weight)
            self.semantic_proj.weight.data.mul_(0.1)
            if self.gate_mode == "learnable":
                self.semantic_gate = nn.Parameter(torch.tensor(-1.5))
            else:
                # Ungated / fixed: q' = q + W e  (equivalent to gate=1)
                self.register_buffer("semantic_gate", torch.tensor(10.0))
```

Bốn điểm hội đồng hay hỏi, đều nằm trong 9 dòng này:

**`bias=False`** — W là một phép projection thuần tuý từ 384 chiều xuống 64 chiều. Thêm bias sẽ cộng một
vector hằng vào **mọi** item, tức là dịch chuyển toàn bộ không gian mà không mang thông tin phân biệt.

**`.mul_(0.1)`** — sau Xavier init, nhân thêm 0.1 để thu nhỏ biên độ đầu ra. Đây là lớp phòng vệ **thứ nhất**
chống việc semantic lấn át CF ở epoch đầu.

**`nn.Parameter(torch.tensor(-1.5))`** — α là **scalar 0-chiều**, tức đúng **một** số cho toàn model, không
phải per-item, không phải per-dimension. σ(−1.5) ≈ 0.18 là lớp phòng vệ **thứ hai**. Vì là `nn.Parameter` nên
nó nằm trong `model.parameters()` và được Adam cập nhật như mọi trọng số khác.

**`register_buffer(..., 10.0)`** cho biến thể ungated — σ(10) ≈ 0.99995 ≈ 1. Dùng buffer thay vì Parameter nên
**không có gradient**, gate bị đóng cứng. Đây là cách cài biến thể ungated mà không phải viết nhánh code
riêng: cùng một công thức, chỉ khác giá trị gate.

> **Câu hỏi cài bẫy:** "Sao không dùng `gate = 1.0` trực tiếp cho ungated?"
> Trả lời: để cả hai biến thể đi qua **đúng cùng một đường tính toán**, loại bỏ khả năng khác biệt kết quả
> đến từ code path khác nhau chứ không phải từ gate.

### Công thức fusion và scoring

```71:88:models/matrix_factorization.py
    def item_vectors(self) -> torch.Tensor:
        q = self.item_embedding.weight
        if self.use_semantic and self.semantic_proj is not None:
            gate = torch.sigmoid(self.semantic_gate)
            return q + gate * self.semantic_proj(self.item_semantic)
        return q

    def forward(
        self,
        user_ids: torch.Tensor,
        item_ids: torch.Tensor,
    ) -> torch.Tensor:
        u = self.user_embedding(user_ids)
        q = self.item_vectors()[item_ids]
        score = (u * q).sum(dim=-1)
        score = score + self.user_bias(user_ids).squeeze(-1)
        score = score + self.item_bias(item_ids).squeeze(-1)
        return score
```

`item_vectors()` tính fusion cho **toàn bộ** catalogue cùng lúc (`[n_items, 64]`) rồi mới index theo batch.
Nhìn có vẻ lãng phí, nhưng đây là chủ ý: `self.semantic_proj(self.item_semantic)` là một phép nhân ma trận
duy nhất trên GPU, nhanh hơn nhiều so với gather rồi project từng batch, và quan trọng hơn là nó đảm bảo
**train và inference dùng chung đúng một hàm** — không có nguy cơ lệch giữa hai đường.

Điểm mấu chốt cho cold-start nằm ở chỗ: gradient chảy về `semantic_proj` và `semantic_gate` từ **mọi** item
xuất hiện trong batch. Nghĩa là W được học từ các warm item, rồi tại inference nó được áp dụng cho cold item
mà cold item đó chưa từng đóng góp một gradient nào. Đây chính là cơ chế transfer khiến cold HR nhảy từ
0.146 lên 0.638.

### `item_semantic` là buffer, không phải parameter

```44:49:models/matrix_factorization.py
        self.semantic_proj: Optional[nn.Linear] = None
        self.register_buffer(
            "item_semantic",
            torch.zeros(n_items, semantic_dim),
            persistent=True,
        )
```

Đây là chỗ chứng minh **"encoder frozen"** bằng code. `item_semantic` là buffer nên:
không nằm trong `parameters()` → optimizer không đụng tới → embedding MiniLM không bao giờ bị cập nhật.
`persistent=True` → vẫn được lưu vào `state_dict()`, nên load checkpoint là dùng lại đúng embedding cũ,
không cần chạy lại encoder.

> Nếu bị hỏi "làm sao chứng minh anh không fine-tune encoder?" → chỉ vào đúng dòng này.

### LightGCN: inject ở layer 0 và xử lý cold item

```177:205:models/matrix_factorization.py
    def _ego_embeddings(self) -> torch.Tensor:
        item_e = self.item_embedding.weight
        if self.use_semantic and self.semantic_proj is not None:
            gate = torch.sigmoid(self.semantic_gate)
            item_e = item_e + gate * self.semantic_proj(self.item_semantic)
        return torch.cat([self.user_embedding.weight, item_e], dim=0)

    def propagate(self, adj: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        adj = adj if adj is not None else self._cached_adj
        if adj is None:
            raise RuntimeError("Adjacency matrix not set. Call set_adj_matrix().")

        ego = self._ego_embeddings()
        all_emb = ego
        embs = [all_emb]
        for _ in range(self.n_layers):
            if adj.is_sparse:
                all_emb = torch.sparse.mm(adj, all_emb)
            else:
                all_emb = adj @ all_emb
            embs.append(all_emb)
        out = torch.stack(embs, dim=0).mean(dim=0)
        user_e = out[: self.n_users]
        item_e = out[self.n_users :]
        # Cold / isolated items: giữ ego (ID + semantic), tránh bị pha loãng về 0
        item_ego = ego[self.n_users :]
        mask = self.item_has_edge.unsqueeze(1)
        item_e = torch.where(mask, item_e, item_ego)
        return user_e, item_e
```

Semantic được cộng vào **trước** vòng lặp propagation, nên nó lan truyền qua graph chứ không chỉ cộng ở output.

Ba dòng cuối là chi tiết dễ bị hỏi nhất. Cold item không có edge, nên sau mỗi bước `sparse.mm` nó nhận về
vector 0. Lấy mean của `[ego, 0, 0, 0]` sẽ làm tín hiệu semantic bị **chia cho 4**. `torch.where` giữ nguyên
ego embedding cho các item cô lập, tránh việc chính cơ chế mình đang muốn đo lại bị pha loãng một cách
nhân tạo. `item_has_edge` được tính trong `set_adj_matrix()` (dòng 162–175) từ chính adjacency.

### BPR loss và normalized adjacency

```225:230:models/matrix_factorization.py
def bpr_loss(
    pos_scores: torch.Tensor,
    neg_scores: torch.Tensor,
) -> torch.Tensor:
    """Bayesian Personalized Ranking loss."""
    return -F.logsigmoid(pos_scores - neg_scores).mean()
```

Đúng công thức Rendle 2009. Dùng `logsigmoid` thay vì `log(sigmoid(...))` để ổn định số học khi hiệu số lớn.

```252:257:models/matrix_factorization.py
    deg = torch.zeros(n, device=device)
    deg.index_add_(0, row, torch.ones_like(values))
    deg_inv_sqrt = deg.clamp(min=1.0).pow(-0.5)
    norm_values = deg_inv_sqrt[row] * values * deg_inv_sqrt[col]

    adj = torch.sparse_coo_tensor(indices, norm_values, (n, n), device=device)
```

Chuẩn hoá đối xứng \(D^{-1/2} A D^{-1/2}\) đúng chuẩn LightGCN. `clamp(min=1.0)` tránh chia cho 0 ở
node bậc 0 (chính là các cold item).

---

## 1.2 `utils/evaluation.py` — nơi định nghĩa protocol

Đây là file **quan trọng nhất về mặt học thuật**, vì nó quyết định cách đọc mọi con số trong Chapter 4.

### Hai protocol nằm trong cùng một hàm

```61:83:utils/evaluation.py
        # Item cold-start: rank ONLY within cold candidates.
        item_filter = list(self.cold_items) if mode == "cold" and self.cold_items else None

        buckets = defaultdict(list)
        max_k = max(ks)
        for user_id in user_ids:
            truth = set(truth_map[user_id])
            filter_for_user = item_filter

            # Sampled-negative protocol (warm/all): 1 positive + N negatives
            if n_neg_samples is not None and mode != "cold" and n_items is not None:
                pos = next(iter(truth))
                seen = set(truth)
                interactions = getattr(recommender, "user_item_history", None)
                if interactions is not None:
                    seen |= set(interactions.get(user_id, []))
                negs: List[int] = []
                while len(negs) < n_neg_samples:
                    j = int(rng.integers(0, n_items))
                    if j not in seen and j not in negs:
                        negs.append(j)
                filter_for_user = [pos] + negs
                truth = {pos}
```

Đọc kỹ điều kiện `mode != "cold"`. Đây chính là dòng code tạo ra sự khác biệt giữa hai cột trong bảng kết quả:

Với **warm / all**: `filter_for_user = [pos] + 100 negatives`. Candidate set có đúng 101 phần tử, `truth` bị
thu về đúng 1 item. Đây là leave-one-out của He et al. 2017.

Với **cold**: nhánh trên bị bỏ qua, `filter_for_user` vẫn là `list(self.cold_items)` — tức **toàn bộ** ~365
cold item, và `truth` giữ nguyên tất cả cold item mà user đó thực sự tương tác. Không có sampling.

> Đây là dòng code anh phải chỉ ra được khi bị hỏi "cold HR 0.638 có phải trên toàn catalogue không?".
> Câu trả lời nằm ở `item_filter = list(self.cold_items)`.

`seen` gộp cả test positives và train history trước khi sample negative → không có negative nào thực ra là
item user đã thích. `rng` khởi tạo từ `seed=42` ở dòng 57 nên bộ negative tái lập được y hệt giữa các model.

### Cơ chế fallback khi model không hỗ trợ `item_filter`

```85:95:utils/evaluation.py
            try:
                recs = recommender.recommend(
                    user_id, top_k=max_k, item_filter=filter_for_user
                )
                pred = [i for i, _ in recs]
            except TypeError:
                recs = recommender.recommend(user_id, top_k=max_k)
                pred = [i for i, _ in recs]
                if filter_for_user is not None:
                    allowed = set(filter_for_user)
                    pred = [i for i in pred if i in allowed]
```

Duck typing: bất kỳ object nào có method `recommend(user_id, top_k, item_filter)` đều đánh giá được.
Nhờ vậy MF+Sem, LightGCN, SASRec, BERT4Rec và SemanticOnly **dùng chung đúng một evaluator** — đây là
lập luận công bằng quan trọng nhất khi hội đồng nghi ngờ so sánh không đồng nhất.

Nhánh `except TypeError` là fallback cho model cũ không nhận `item_filter`: lọc **sau** khi đã lấy top-K.
Lưu ý đây là fallback kém chính xác hơn (có thể trả về ít hơn K item), nhưng tất cả model trong luận văn
đều hỗ trợ `item_filter` nên nhánh này không được kích hoạt.

---

## 1.3 `data_processing/splits.py` — cách tạo cold-start

```49:68:data_processing/splits.py
def mark_cold_start_items(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    item_col: str = "itemId",
    cold_ratio: float = 0.10,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, Set[int]]:
    """
    Move all interactions of a random cold_ratio of items from train into test,
    so those items have no training interactions (item cold-start).
    """
    rng = np.random.default_rng(seed)
    all_items = np.array(sorted(set(train_df[item_col].unique()) | set(test_df[item_col].unique())))
    n_cold = max(1, int(len(all_items) * cold_ratio))
    cold_items = set(rng.choice(all_items, size=n_cold, replace=False).tolist())

    cold_train = train_df[train_df[item_col].isin(cold_items)]
    warm_train = train_df[~train_df[item_col].isin(cold_items)]
    new_test = pd.concat([test_df, cold_train], ignore_index=True)
    return warm_train.reset_index(drop=True), new_test.reset_index(drop=True), cold_items
```

Ba điểm cần nói chính xác:

**Gỡ toàn bộ, không phải một phần.** `warm_train` loại **mọi** dòng có item thuộc `cold_items`. Cold item
thực sự có 0 interaction trong train — đây là cold-start thật, không phải few-shot.

**Không vứt dữ liệu.** Các interaction bị gỡ được `concat` vào test set, nên chúng trở thành ground truth
để đánh giá. Đó là lý do cold test set đủ lớn để tính metric ổn định.

**`sorted()` trước khi `rng.choice`.** Chi tiết nhỏ nhưng quan trọng cho reproducibility: `set` trong Python
không đảm bảo thứ tự khi convert sang array, `sorted()` cố định thứ tự nên cùng seed luôn cho cùng tập cold.

> **Hạn chế phải tự nêu:** `rng.choice` là uniform, nên cold set chứa cả item phổ biến. Thực tế item mới
> thường là item chưa ai biết. Xem câu C5 trong `DEFENSE_QA.md`.

---

## 1.4 `models/hybrid_recommender.py` — orchestrator

### Multi-negative BPR

```255:261:models/hybrid_recommender.py
                    else:
                        # neg: [B, K]
                        bsz, k = neg.shape
                        users_e = users.unsqueeze(1).expand(-1, k).reshape(-1)
                        neg_flat = neg.reshape(-1)
                        neg_s = self.cf_model(users_e, neg_flat).view(bsz, k)
                        loss = -F.logsigmoid(pos_s.unsqueeze(1) - neg_s).mean()
```

Với `NEG_PER_POS = 4`: mở rộng user thành `[B*4]`, tính score cho `[B*4]` negative, reshape về `[B, 4]`,
rồi broadcast `pos_s` từ `[B]` thành `[B, 1]`. Kết quả là ma trận hiệu `[B, 4]` — mỗi positive được so với
cả 4 negative trong **một** lần forward. Nhanh hơn nhiều so với lặp 4 lần.

`.mean()` trên cả hai chiều nên loss không bị scale theo K — đổi `NEG_PER_POS` không cần chỉnh learning rate.

### Vì sao AMP bị tắt cho LightGCN

```92:93:models/hybrid_recommender.py
        # LightGCN uses torch.sparse.mm which does not support fp16/Half on CUDA
        self.use_amp = use_amp and device.startswith("cuda") and backbone != "lightgcn"
```

Chi tiết kỹ thuật, nhưng nếu bị hỏi "sao LightGCN train chậm hơn?" thì đây là câu trả lời.

### Inference: thứ tự exclude rồi mới filter

```296:307:models/hybrid_recommender.py
        if exclude_seen:
            for seen in self.user_item_history.get(user_id, set()):
                if 0 <= seen < len(scores):
                    scores[seen] = -1e9
        if item_filter is not None:
            mask = np.full_like(scores, -1e9)
            for i in item_filter:
                if 0 <= i < len(scores):
                    mask[i] = scores[i]
            scores = mask
        top_idx = np.argpartition(-scores, min(top_k, len(scores) - 1))[:top_k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
```

Thứ tự quan trọng: loại train history **trước**, rồi mới áp candidate filter. Nếu làm ngược lại, một item vừa
nằm trong candidate set vừa nằm trong train history có thể lọt vào top-K → rò rỉ.

`argpartition` là O(n) để lấy top-K chưa sắp xếp, rồi `argsort` chỉ trên K phần tử đó. Nhanh hơn sort toàn bộ
`n_items` — đáng kể khi catalogue lớn.

---

# TIER 2 — Nên nắm, hay bị hỏi ở nhóm E

## 2.1 `rag/explanation_generator.py`

### Index

```83:99:rag/explanation_generator.py
    def build_index(self, batch_size: int = 64):
        """Encode all chunks and build a FAISS IndexFlatIP (cosine via L2-norm)."""
        if not self.chunks:
            self._index = None
            return
        import faiss

        encoder = self._ensure_encoder()
        embs = encoder.encode(
            self.chunks,
            convert_to_numpy=True,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(self.chunks) > 200,
        ).astype(np.float32)
        index = faiss.IndexFlatIP(embs.shape[1])
        index.add(embs)
```

`IndexFlatIP` là inner product. Vì `normalize_embeddings=True` nên inner product **chính là** cosine
similarity — mẹo chuẩn để dùng FAISS cho cosine. `Flat` là exact search, không xấp xỉ, phù hợp quy mô
vài nghìn chunk và đảm bảo kết quả tái lập chính xác.

Encoder ở đây là **cùng** `encoder_name` với `LLMSemanticBridge`. Đó là ý nghĩa cụ thể của câu
"prediction và explanation dùng chung một frozen encoder" trên slide kiến trúc.

### Luôn đưa metadata của chính item vào evidence

```138:142:rag/explanation_generator.py
        hits = self.retrieve(query)
        if item_key in self.item_contexts:
            hits = [
                (self.item_contexts[item_key], 1.0, {"item_id": item_id, "kind": "item"})
            ] + hits
```

Chèn thẳng metadata của item được recommend lên **đầu** danh sách evidence với score 1.0, không phụ thuộc
FAISS có tìm ra nó hay không. Lý do: lời giải thích cho item X mà không có thông tin về X thì vô nghĩa.
`_template_explanation` cũng dựa vào quy ước này — nó lấy `evidence_texts[0]` làm candidate (dòng 216).

### Filter quyết định template hay LLM

```319:330:rag/explanation_generator.py
        try:
            llm_text = self._generate_with_llm(prompt)
            if not llm_text or not self._llm_looks_clean(llm_text, evidence_texts):
                return grounded, "template"
            f_llm = self.faithfulness_score(llm_text, evidence_texts)
            f_tpl = self.faithfulness_score(grounded, evidence_texts)
            # Accept LLM only when competitive with the clean template
            if f_llm >= max(0.20, f_tpl * 0.75) and len(llm_text) <= 280:
                return llm_text, "llm"
            return grounded, "template"
        except Exception:
            return grounded, "template"
```

Đây là code đằng sau câu "template thắng là **thiết kế**, không phải thất bại". GPT-2 phải vượt **ba** cửa:
qua được `_llm_looks_clean` (không echo prompt, không hallucinate, có ít nhất vài token từ evidence),
đạt faithfulness ≥ max(0.20, 75% của template), và ngắn hơn 280 ký tự. Không đạt bất kỳ điều kiện nào →
fallback về template. Kết quả trả về kèm `mode` ∈ {`template`, `llm`} nên **kiểm chứng được** trong output JSON.

### Định nghĩa faithfulness

```364:377:rag/explanation_generator.py
    @staticmethod
    def faithfulness_score(explanation: str, evidence_texts: List[str]) -> float:
        """Lexical faithfulness: fraction of evidence tokens (len>=4) in explanation."""
        if not evidence_texts or not explanation:
            return 0.0
        expl = explanation.lower()
        tokens = set()
        for t in evidence_texts:
            for w in re.findall(r"[a-zA-Z]{4,}", t.lower()):
                tokens.add(w)
        if not tokens:
            return 0.0
        hit = sum(1 for w in tokens if w in expl)
        return hit / len(tokens)
```

Phải hiểu chính xác mẫu số: đây là **recall trên tập token của evidence**, không phải precision trên
explanation. Lọc `[a-zA-Z]{4,}` để bỏ stopword ngắn. Hạn chế tự nêu: dùng `in` để kiểm tra substring nên
"war" khớp cả trong "warm" — đây là một nguồn nhiễu nhỏ, và cũng là một lý do nữa cần ROUGE-L / BERTScore
bổ sung. Xem câu E1.

## 2.2 `utils/explanation_metrics.py`

ROUGE-L được cài tay bằng LCS với **rolling DP** (chỉ giữ 2 hàng, O(m) bộ nhớ thay vì O(n·m)) nên không cần
thêm dependency. `rouge_l_against_evidence` lấy **max** trên từng evidence chunk và trên chuỗi ghép — nghĩa là
explanation chỉ cần bám tốt **một** nguồn là đủ, không bị phạt vì không bao phủ hết mọi evidence.
`bertscore_f1` trả `None` nếu chưa cài `bert-score`, để pipeline không vỡ.

## 2.3 `models/bert4rec.py` vs `models/sasrec.py`

Khác biệt cốt lõi chỉ nằm ở **attention mask** và **vocab**:

| | SASRec | BERT4Rec |
|---|---|---|
| Attention | Causal (`torch.triu(..., diagonal=1)`) | Bidirectional (không mask) |
| Training | Next-item, BPR 1 negative | Cloze, cross-entropy trên vị trí bị mask |
| Token id | `item + 1`, 0 = PAD | `item + 2`, 0 = PAD, 1 = MASK |
| Inference | Lấy hidden state ở vị trí cuối | Append `[MASK]` rồi lấy hidden state tại đó |
| Early stopping | Theo training loss | Theo **val HR@10** (100-neg) sau `min_epochs=30` |

Dòng đáng chỉ nhất trong `bert4rec.py` là chỗ **không** truyền `attn_mask` — đó chính là "bidirectional":

```96:100:models/bert4rec.py
            q = attn_norm(x)
            # No causal mask — full bidirectional attention (BERT4Rec).
            y, _ = attn(q, q, q, key_padding_mask=pad_mask, need_weights=False)
            x = x + y
            x = ffn(ffn_norm(x))
```

Và trong `scripts/train_eval_bert4rec.py`, hàm `split_train_val_sequences` + `validate_hr_at_10` là bằng chứng
**không rò rỉ test** (câu C7): validation lấy item cuối của chuỗi **train**, test LOO chính thức không bị chạm.
`min_epochs` tồn tại vì Cloze training có giai đoạn đầu rất nhiễu, dừng sớm sẽ đánh giá thấp baseline một
cách không công bằng — và baseline yếu thì kết luận của luận văn cũng mất giá trị.

## 2.4 `models/llm_semantic_bridge.py`

```108:121:models/llm_semantic_bridge.py
    def build_item_matrix(
        self,
        n_items: int,
        item_type: str,
        fill_missing: bool = True,
    ) -> torch.Tensor:
        """Dense [n_items, dim] tensor aligned to mapped item ids."""
        store = self.book_embeddings if item_type == "book" else self.movie_embeddings
        dim = self.embedding_dim
        mat = np.zeros((n_items, dim), dtype=np.float32)
        for iid, emb in store.items():
            if 0 <= iid < n_items:
                mat[iid] = emb
                dim = emb.shape[0]
```

Item không có metadata sẽ giữ vector 0 → `W·0 = 0` → fusion không đóng góp gì → model tự động suy giảm về
MF thuần cho item đó. Đây chính là cơ chế đằng sau câu trả lời G3 ("nếu metadata thiếu thì sao?"),
và nó là **graceful degradation** chứ không phải crash.

`book_embeddings` và `movie_embeddings` là hai dict **tách biệt nhưng cùng encoder**, nên `cosine_similarity`
giữa hai store là hợp lệ về mặt hình học — đó là toàn bộ ý nghĩa của "semantic bridge".

---

# TIER 3 — Chỉ nêu khi được hỏi

## 3.1 `train/train_hybrid.py`

Điểm đáng nói duy nhất là bảng `spec` (dòng 267–276): mọi biến thể được khai báo declarative dưới dạng
`(display_name, backbone, use_semantic, gate_mode)`, rồi chạy qua **cùng một** hàm `run_one_model`. Nhờ vậy
`mf`, `mf+sem`, `mf+sem_ungated` khác nhau **đúng một tham số** — đó là định nghĩa của một ablation sạch.

## 3.2 `config.py`

Toàn bộ hyperparameter tập trung một chỗ, tái lập được. Các số hay bị hỏi:
`CF_EMBEDDING_DIM = 64`, `SEMANTIC_DIM = 384`, `NEG_PER_POS = 4`, `POSITIVE_RATING_THRESHOLD = 3.5`,
`COLD_START_ITEM_RATIO = 0.10`, `EVAL_NEG_SAMPLES = 100`, `EPOCHS = 80`, `SEED = 42`.

---

# CHECKLIST: 8 đoạn code phải mở được trong 10 giây

Trước buổi bảo vệ, mở sẵn 8 file này thành 8 tab trong IDE:

| # | Câu hỏi | File | Dòng |
|---|---------|------|------|
| 1 | "Công thức fusion ở đâu?" | `models/matrix_factorization.py` | 71–76 |
| 2 | "Chứng minh encoder frozen?" | `models/matrix_factorization.py` | 44–49 |
| 3 | "Gate là scalar hay per-item?" | `models/matrix_factorization.py` | 54–58 |
| 4 | "Cold HR có phải toàn catalogue?" | `utils/evaluation.py` | 61–62 |
| 5 | "Protocol 100-neg cài thế nào?" | `utils/evaluation.py` | 70–83 |
| 6 | "Cold item được tạo ra sao?" | `data_processing/splits.py` | 60–68 |
| 7 | "Sao template thắng GPT-2?" | `rag/explanation_generator.py` | 319–330 |
| 8 | "BERT4Rec có rò rỉ test không?" | `scripts/train_eval_bert4rec.py` | `split_train_val_sequences` |

---

# BA ĐIỂM YẾU TRONG CODE — tự nêu trước khi bị bắt

**`faithfulness_score` dùng substring matching.** `"war" in "warm"` trả về `True`, nên điểm bị thổi lên
một chút. Đã bù bằng ROUGE-L (token-level, có thứ tự) và BERTScore.

**SASRec và BERT4Rec không cùng chất lượng training.** SASRec early-stop theo training loss, BERT4Rec theo
validation HR@10. BERT4Rec được huấn luyện cẩn thận hơn — nhưng vì BERT4Rec là baseline **mạnh hơn** và nó
vẫn thua ở cold, sự chênh lệch này **không** làm lợi cho luận văn. Xem câu D6.

**Nhánh fallback `except TypeError` trong evaluator** sẽ cho kết quả kém chính xác nếu có model không hỗ trợ
`item_filter`. Trong luận văn không model nào rơi vào nhánh này, nhưng nó vẫn nằm trong code.
