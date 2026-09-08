"""Generate defense PowerPoint from slide outline."""
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

DOCS = Path(__file__).resolve().parent.parent / "docs"
OUT = DOCS / "Defense_Presentation.pptx"
ARCH_FIG = DOCS / "figures" / "architecture.png"

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)


def set_run(run, size=20, bold=False):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.name = "Calibri"
    run.font.color.rgb = RGBColor(0x1A, 0x1A, 0x1A)


def add_title_slide(prs, title, subtitle_lines):
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank
    box = slide.shapes.add_textbox(Inches(0.6), Inches(1.8), Inches(12.1), Inches(2.2))
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = title
    set_run(r, size=26, bold=True)

    sub = slide.shapes.add_textbox(Inches(0.8), Inches(4.2), Inches(11.7), Inches(2.5))
    stf = sub.text_frame
    stf.word_wrap = True
    for i, line in enumerate(subtitle_lines):
        p = stf.paragraphs[0] if i == 0 else stf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = line
        set_run(r, size=18, bold=False)
    return slide


def add_bullets(prs, title, bullets, note=None):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    # title
    tbox = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(12.3), Inches(0.8))
    tp = tbox.text_frame.paragraphs[0]
    tr = tp.add_run()
    tr.text = title
    set_run(tr, size=24, bold=True)

    body = slide.shapes.add_textbox(Inches(0.6), Inches(1.2), Inches(12.1), Inches(5.6))
    tf = body.text_frame
    tf.word_wrap = True
    for i, b in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.level = 0
        r = p.add_run()
        r.text = "•  " + b
        set_run(r, size=18)

    if note:
        nbox = slide.shapes.add_textbox(Inches(0.5), Inches(6.85), Inches(12.3), Inches(0.5))
        np = nbox.text_frame.paragraphs[0]
        nr = np.add_run()
        nr.text = "Ghi chú: " + note
        set_run(nr, size=12)
        nr.font.color.rgb = RGBColor(0x44, 0x44, 0x66)
    return slide


def add_picture_slide(prs, title, image_path, note=None):
    """Ảnh canh giữa, scale vừa vùng trống dưới tiêu đề."""
    from PIL import Image

    slide = prs.slides.add_slide(prs.slide_layouts[6])
    tbox = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(12.3), Inches(0.8))
    tr = tbox.text_frame.paragraphs[0].add_run()
    tr.text = title
    set_run(tr, size=24, bold=True)

    top_margin, bottom_margin = 1.25, 0.55 if not note else 1.0
    avail_w, avail_h = 12.3, 7.5 - top_margin - bottom_margin
    px_w, px_h = Image.open(image_path).size
    scale = min(avail_w / px_w, avail_h / px_h)
    w, h = px_w * scale, px_h * scale
    slide.shapes.add_picture(
        str(image_path),
        Inches((13.333 - w) / 2),
        Inches(top_margin + (avail_h - h) / 2),
        width=Inches(w),
    )

    if note:
        nbox = slide.shapes.add_textbox(Inches(0.5), Inches(6.85), Inches(12.3), Inches(0.5))
        nr = nbox.text_frame.paragraphs[0].add_run()
        nr.text = "Ghi chú: " + note
        set_run(nr, size=12)
        nr.font.color.rgb = RGBColor(0x44, 0x44, 0x66)
    return slide


def add_table_slide(prs, title, headers, rows, note=None):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    tbox = slide.shapes.add_textbox(Inches(0.5), Inches(0.25), Inches(12.3), Inches(0.7))
    tr = tbox.text_frame.paragraphs[0].add_run()
    tr.text = title
    set_run(tr, size=22, bold=True)

    cols = len(headers)
    nrows = len(rows) + 1
    table_shape = slide.shapes.add_table(
        nrows, cols, Inches(0.7), Inches(1.2), Inches(11.8), Inches(0.45 * nrows)
    )
    table = table_shape.table
    for j, h in enumerate(headers):
        cell = table.cell(0, j)
        cell.text = h
        for p in cell.text_frame.paragraphs:
            for run in p.runs:
                set_run(run, size=14, bold=True)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = table.cell(i + 1, j)
            cell.text = str(val)
            for p in cell.text_frame.paragraphs:
                for run in p.runs:
                    set_run(run, size=14, bold=False)

    if note:
        nbox = slide.shapes.add_textbox(Inches(0.5), Inches(6.7), Inches(12.3), Inches(0.6))
        nr = nbox.text_frame.paragraphs[0].add_run()
        nr.text = note
        set_run(nr, size=13)
        nr.font.color.rgb = RGBColor(0x44, 0x44, 0x66)
    return slide


def main():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    add_title_slide(
        prs,
        "Integrating LLMs into Explanatory Book & Movie\nRecommender Systems for Accuracy & Cold-Start",
        [
            "Master's Thesis Defense",
            "Pham Huynh Long  |  Supervisor: Dr. Nguyen Luong Vuong",
            "FPT University",
        ],
    )

    add_bullets(
        prs,
        "Outline",
        [
            "Motivation & problem",
            "Research questions & contributions (novelty)",
            "Proposed method (gated semantic fusion + RAG)",
            "Experimental design (protocols & baselines)",
            "Main results (incl. SASRec / BERT4Rec)",
            "Demo, limitations, conclusion",
        ],
    )

    add_bullets(
        prs,
        "Motivation",
        [
            "CF (MF / LightGCN) is strong on warm items with dense history",
            "Fails on item cold-start (few/no training edges)",
            "Content-only helps cold items but underuses collective taste",
            "Score-only lists weaken user trust (explainability)",
            "This thesis: encoder-style LLM (not generative LLM-as-ranker)",
        ],
        note="Books–movies: thematic overlap, NO shared users → no supervised CDR claim.",
    )

    add_bullets(
        prs,
        "Terminology (used consistently)",
        [
            "Hybrid recommender = overall CF + content system",
            "Gated semantic fusion = q'_i = q_i + σ(α) W e_i",
            "MF+Sem = MF + gated fusion (default production)",
            "Semantic bridge = shared MiniLM space for book↔movie retrieval",
            "Ungated fusion = ablation with σ(α) = 1",
        ],
    )

    add_bullets(
        prs,
        "Research Questions",
        [
            "RQ1: Does gated semantic fusion improve cold metrics vs MF/LightGCN without hurting warm vs pure CF?",
            "RQ2: Learnable gate vs ungated (σ(α)=1)?",
            "RQ3: Can RAG achieve measurable grounding (faithfulness + ROUGE-L + BERTScore)?",
            "RQ4: Does the semantic bridge support measurable book→movie retrieval under pseudo-labels?",
        ],
    )

    add_bullets(
        prs,
        "What is novel — and what is not",
        [
            "NOT novel: gating as a generic deep-learning operator",
            "Contribution = problem-specific integration package:",
            "  (i) frozen Sentence-BERT across rank + RAG + bridge",
            "  (ii) learnable gate + 80-epoch gated vs ungated ablation",
            "  (iii) dual protocol: warm 100-neg / cold candidate-set",
            "  (iv) RAG with faithfulness filter + ROUGE-L / BERTScore",
            "  (v) book–movie semantic bridge + reproducible CineBridge demo",
        ],
        note="Vs classical hybrids: one BPR objective. Vs P5-style: CF for warm; generation for top-K explanations.",
    )

    arch_note = (
        "Prediction block va explanation block dung chung mot frozen encoder "
        "-> semantic geometry nhat quan cho ranking, RAG va cross-domain."
    )
    if ARCH_FIG.exists():
        add_picture_slide(prs, "Architecture (high level)", ARCH_FIG, note=arch_note)
    else:
        add_bullets(
            prs,
            "Architecture (high level)",
            [
                "Left path: metadata → frozen MiniLM → e_i",
                "Right path: interactions → MF / LightGCN → q_i",
                "Merge: gated semantic fusion → Top-K ranking",
                "Then: FAISS retrieve → explanation (template / LLM)",
                "Side path: semantic bridge for book↔movie retrieval",
            ],
            note="Chay scripts/make_architecture_figure.py de sinh hinh roi build lai.",
        )

    add_bullets(
        prs,
        "Gated semantic fusion",
        [
            "q'_i = q_i + σ(α) W e_i",
            "ŷ_ui = p_uᵀ q'_i + b_u + b_i",
            "e_i: MiniLM 384-d, frozen; W maps to d = 64",
            "α learnable; init −1.5 ⇒ σ(α) ≈ 0.18 (start near pure CF)",
            "After ablation: σ(α) ≈ 0.43",
            "Training: multi-negative BPR, K = 4; rating ≥ 3.5",
        ],
    )

    add_bullets(
        prs,
        "Evaluation protocols (critical)",
        [
            "Warm: leave-one-out + rank positive vs 100 random negatives (He et al., 2017)",
            "Cold: rank ONLY within cold candidates (~10% items with train edges removed)",
            "Headline metrics: HR@10, NDCG@10",
            "Cold HR@10 is NOT full-catalog hit rate",
            "Full-catalog metrics are diagnostic only — not defense headlines",
        ],
    )

    add_bullets(
        prs,
        "RAG explanations",
        [
            "FAISS index over metadata/reviews (same MiniLM)",
            "Retrieve top-k evidence (k = 5)",
            "Optional GPT-2 generation ≤ 2 sentences from evidence only",
            "Accept LLM only if short + clean + faithful; else grounded template",
            "Metrics: lexical faithfulness + ROUGE-L + BERTScore",
        ],
    )

    add_table_slide(
        prs,
        "Datasets (after preprocessing)",
        ["Dataset", "Users", "Items", "Train", "Cold", "Sparsity"],
        [
            ["MovieLens small", "610", "3650", "80,689", "365", "0.959"],
            ["MovieLens 1M", "6040", "3416", "883,268", "341", "0.952"],
            ["Amazon Books", "645", "708", "7,020", "70", "0.982"],
        ],
    )

    add_bullets(
        prs,
        "Baselines & selection rationale",
        [
            "Run: MF, MF+Sem (gated/ungated), LightGCN (±Sem), Semantic-only",
            "Stronger sequential: SASRec + BERT4Rec (same protocols)",
            "UltraGCN / SimGCL / SimpleX: warm CF refinements — out of scope for content-injection ablation",
            "Generative LLM rankers (P5-style): different serving budget & paradigm",
        ],
    )

    add_table_slide(
        prs,
        "Results — MovieLens small (HR@10)",
        ["Model", "Warm", "Cold"],
        [
            ["MF", "0.563", "0.146"],
            ["MF+Sem (gated)", "0.669", "0.638"],
            ["BERT4Rec", "0.644", "0.208"],
            ["SASRec", "0.461", "0.313"],
        ],
        note=(
            "Cold jump 0.146 -> 0.638 is the main defense headline. "
            "Warm is a tie: MF+Sem leads HR@10 (0.669 vs 0.644), "
            "BERT4Rec leads NDCG@10 (0.413 vs 0.389)."
        ),
    )

    add_table_slide(
        prs,
        "Results — MovieLens 1M (HR@10) — honest reading",
        ["Model", "Warm", "Cold"],
        [
            ["MF", "0.524", "0.278"],
            ["MF+Sem", "0.588", "0.614"],
            ["BERT4Rec", "0.785", "0.223"],
            ["SASRec", "0.535", "0.281"],
        ],
        note="BERT4Rec wins WARM on denser logs; MF+Sem still dominates COLD (0.614 vs 0.223).",
    )

    add_table_slide(
        prs,
        "Results — Amazon Books (HR@10)",
        ["Model", "Warm", "Cold"],
        [
            ["MF", "0.470", "0.239"],
            ["MF+Sem", "0.497", "0.594"],
            ["Semantic-only", "0.069", "0.396"],
        ],
        note="Noisy book text; cold gains from gated fusion remain large.",
    )

    add_table_slide(
        prs,
        "Gate ablation (ML-small, 80 epochs)",
        ["Model", "Warm HR@10", "Cold HR@10"],
        [
            ["MF", "0.563", "0.146"],
            ["MF+Sem gated", "0.669", "0.638"],
            ["MF+Sem ungated", "0.666", "0.686"],
        ],
        note="Ungated can edge cold; gated (σ(α)≈0.43) kept as controllable production default.",
    )

    add_bullets(
        prs,
        "Explainability metrics (RAG demo)",
        [
            "Multi-user demo (5 users × top-5):",
            "  Lexical faithfulness ≈ 0.72",
            "  ROUGE-L F1 ≈ 0.44",
            "  BERTScore F1 ≈ 0.84",
            "Typical mode: grounded template",
            "Limits: automatic proxies ≠ human trust; human/GPT-as-judge = future work",
        ],
    )

    add_bullets(
        prs,
        "Semantic bridge & demo",
        [
            "Book→movie retrieval (pseudo-labels): HR@10 ≈ 0.673, NDCG@10 ≈ 0.289",
            "Case study — NOT supervised CDR (no shared users)",
            "CineBridge (Streamlit): search, likes, warm/cold recs, evidence, transfer",
        ],
    )

    add_bullets(
        prs,
        "Answers to RQs",
        [
            "RQ1: Yes for cold; warm ≥ MF; BERT4Rec can lead warm on ML-1M",
            "RQ2: Ungated may edge cold; gated = controllable production default",
            "RQ3: Measurable grounding (0.72 / 0.44 / 0.84); no human study yet",
            "RQ4: Bridge measurable (~0.67 HR@10) under pseudo-labels",
        ],
    )

    add_bullets(
        prs,
        "Limitations & future work",
        [
            "No human / GPT-as-judge explanation study yet",
            "No sequential+semantic hybrid encoder yet",
            "Small generator (GPT-2); noisy Amazon metadata",
            "Future: LoRA on encoder, stronger generators, supervised CDR if overlap exists, online A/B of gate",
        ],
    )

    add_bullets(
        prs,
        "Conclusion",
        [
            "Encoder-style LLMs suffice for a strong media hybrid when fused carefully into CF",
            "MF+Sem recommended when cold-start + one deployable stack matter",
            "BERT4Rec shows sequential strength on dense warm logs — reported honestly",
            "RAG + semantic bridge + demo complete the system beyond a scoring trick",
        ],
    )

    add_title_slide(
        prs,
        "Thank you",
        [
            "Questions welcome",
            "Code: github.com/dogeboiz/hybrid_recommender_system_with_llm_demo",
        ],
    )

    # Backup slides
    add_table_slide(
        prs,
        "[Backup] MF+Sem vs BERT4Rec (ML-1M)",
        ["", "Warm HR@10", "Cold HR@10", "Needs content?"],
        [
            ["BERT4Rec", "0.785", "0.223", "No"],
            ["MF+Sem", "0.588", "0.614", "Yes (MiniLM)"],
        ],
        note="Different strengths: sequential warm vs hybrid cold-start.",
    )

    add_bullets(
        prs,
        "[Backup] Why cold candidate ranking?",
        [
            "In full catalog, cold items almost never enter global top-10",
            "Metrics would look near zero even with good content scoring",
            "Candidate-set ranking makes content quality measurable",
            "Always disclose protocol when comparing absolute numbers across papers",
        ],
    )

    add_bullets(
        prs,
        "[Backup] What we do NOT claim",
        [
            "Supervised cross-domain recommendation with shared users",
            "End-to-end generative LLM-as-ranker",
            "Lexical faithfulness = human trust",
            "Inflated relative gains from old toy demos",
            "MF+Sem always #1 on warm under every protocol/dataset",
        ],
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT))
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
