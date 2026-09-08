"""
CineBridge — gợi ý phim & sách.
Chạy: streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import html
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Authenticate Hugging Face before loading models
try:
    from utils.hf_auth import load_hf_token

    load_hf_token(ROOT)
except Exception:
    pass

import streamlit as st

from app.service import DemoEngine, list_checkpoints, pick_checkpoint

st.set_page_config(
    page_title="CineBridge — Phim & Sách",
    page_icon="🎬",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
<style>
  @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Outfit:wght@400;500;600&display=swap');

  header[data-testid="stHeader"] { background: transparent !important; height: 0 !important; }
  [data-testid="stToolbar"] { display: none !important; }
  [data-testid="stDecoration"] { display: none !important; }
  #MainMenu { visibility: hidden !important; }
  footer { visibility: hidden !important; }
  [data-testid="stSidebar"] { display: none !important; }

  .stApp {
    background:
      radial-gradient(1000px 420px at 8% 0%, #3d2a1a66 0%, transparent 55%),
      radial-gradient(800px 360px at 100% 0%, #1a2a3d55 0%, transparent 50%),
      linear-gradient(180deg, #0f1218 0%, #1a1512 50%, #12151c 100%);
    color: #f2ebe3;
  }
  .block-container {
    padding-top: 3.5rem !important;
    padding-bottom: 3rem !important;
    max-width: 920px;
  }
  html, body, [class*="css"] { font-family: "Outfit", system-ui, sans-serif; }
  h1, h2, h3, .brand {
    font-family: "Fraunces", Georgia, serif !important;
    letter-spacing: -0.02em;
  }
  .brand { font-size: clamp(2rem, 5vw, 2.75rem); font-weight: 700; margin: 0; color: #f0d7b0; }
  .tagline { color: #b9a99a; font-size: 1.05rem; margin: 0.4rem 0 0; }
  .movie-card {
    background: linear-gradient(145deg, #221c18, #1a1e26);
    border: 1px solid #3a322c;
    border-radius: 14px;
    padding: 1rem 1.15rem;
    margin-bottom: 0.75rem;
  }
  .movie-card h4 { margin: 0 0 0.25rem; color: #f6efe6; font-size: 1.1rem; }
  .genres { color: #c4a574; font-size: 0.9rem; }
  .snippet { color: #a89a8c; font-size: 0.85rem; margin-top: 0.25rem; }
  .why {
    margin-top: 0.55rem; padding: 0.55rem 0.7rem;
    background: #141820; border-left: 3px solid #c4a574;
    color: #d9d0c6; font-size: 0.92rem; border-radius: 0 8px 8px 0;
  }
  .chip {
    display: inline-block; background: #2a231e; border: 1px solid #4a3f36;
    color: #e8dccf; border-radius: 999px; padding: 0.25rem 0.75rem;
    margin: 0.2rem; font-size: 0.85rem;
  }
  .stButton > button {
    background: linear-gradient(135deg, #c4924a, #a67c3d) !important;
    color: #1a120c !important; border: none !important; font-weight: 600 !important;
  }

  /* ---- Picker: numbered step heading ---- */
  .step-head {
    display: flex; align-items: center; gap: 0.65rem;
    font-family: "Fraunces", Georgia, serif;
    font-size: 1.35rem; font-weight: 600; color: #f0d7b0;
    margin: 0.4rem 0 0.9rem;
  }
  .step-num {
    display: inline-flex; align-items: center; justify-content: center;
    width: 1.75rem; height: 1.75rem; flex: none; border-radius: 50%;
    background: linear-gradient(135deg, #c4924a, #a67c3d); color: #1a120c;
    font-family: "Outfit", sans-serif; font-size: 0.95rem; font-weight: 700;
  }

  /* ---- Picker: one result row ---- */
  .res-title { color: #f2ebe3; font-size: 0.97rem; font-weight: 500; line-height: 1.3; }
  .res-sub { color: #9c8f81; font-size: 0.8rem; margin-top: 0.1rem; line-height: 1.3; }

  /* ---- Picker: scrollable result panel ---- */
  [class*="st-key-results_"] { border-color: #3a322c !important; border-radius: 12px !important; }
  [class*="st-key-results_"] [data-testid="stVerticalBlock"] { gap: 0.4rem; }
  [class*="st-key-results_"] .stButton > button {
    width: 100%; min-height: 2.1rem; padding: 0.1rem 0 !important;
    background: #2a231e !important; color: #e8dccf !important;
    border: 1px solid #4a3f36 !important; font-size: 1rem !important;
  }
  [class*="st-key-results_"] .stButton > button:hover {
    background: linear-gradient(135deg, #c4924a, #a67c3d) !important;
    color: #1a120c !important; border-color: transparent !important;
  }
  [class*="st-key-results_"] .stButton > button:disabled {
    background: #1b2a1f !important; color: #7cae85 !important;
    border-color: #33513a !important; opacity: 1 !important;
  }

  /* ---- Picker: selected items as removable chips ---- */
  [class*="st-key-chips_"] [data-testid="stVerticalBlock"] { gap: 0.35rem; }
  [class*="st-key-chips_"] .stButton > button {
    width: 100%; border-radius: 999px !important;
    background: #2a231e !important; color: #e8dccf !important;
    border: 1px solid #4a3f36 !important;
    font-weight: 500 !important; font-size: 0.84rem !important;
    padding: 0.3rem 0.7rem !important; min-height: 0 !important;
  }
  [class*="st-key-chips_"] .stButton > button:hover {
    background: #30201e !important; color: #f0a9a2 !important;
    border-color: #8c4b45 !important;
  }
  .picked-bar {
    display: flex; align-items: baseline; gap: 0.5rem;
    margin: 1.1rem 0 0.55rem;
  }
  .picked-count { color: #f0d7b0; font-weight: 600; font-size: 0.98rem; }
  .picked-hint { color: #8c8075; font-size: 0.84rem; }
  .picked-empty {
    border: 1px dashed #3f372f; border-radius: 12px;
    padding: 0.85rem 1rem; color: #8c8075; font-size: 0.9rem;
  }
</style>
""",
    unsafe_allow_html=True,
)

APP_CACHE_VER = 7


@st.cache_resource(show_spinner="Đang tải model…")
def load_engine(ckpt_path: str, domain: str, ver: int) -> DemoEngine:
    return DemoEngine(Path(ckpt_path), use_rag=True, domain=domain)


def genres_from_catalog(catalog: dict) -> list:
    gens: set = set()
    for info in (catalog or {}).values():
        if not isinstance(info, dict):
            continue
        for g in str(info.get("genres") or "").replace("/", "|").split("|"):
            g = g.strip()
            if g and g.lower() != "(no genres listed)":
                gens.add(g)
    return sorted(gens)


def search_catalog(engine: DemoEngine, query: str, genre: str | None, limit: int = 25):
    try:
        return engine.search_items(query, limit=limit, genres=genre)
    except Exception:
        return engine.search_movies(query, limit=limit, genres=genre)


def popular_catalog(engine: DemoEngine, genre: str | None, limit: int = 40):
    """Popular items, with fallback if a stale cached engine is still in memory."""
    fn = getattr(engine, "popular_items", None)
    if callable(fn):
        return fn(limit=limit, genres=genre)
    return search_catalog(engine, "", genre, limit=limit)


def esc(text: str) -> str:
    """Escape user/catalog text before injecting into markdown HTML."""
    return html.escape(str(text or ""))


MAX_RESULTS = 40


def render_picker(domain: str, engine: DemoEngine, liked_key: str) -> None:
    """Step 1: search the catalog and build the liked-items list."""
    noun = "sách" if domain == "book" else "phim"
    placeholder = (
        "Ví dụ: spiritual, mystery, lessons of life…"
        if domain == "book"
        else "Ví dụ: Inception, Matrix, comedy…"
    )
    liked: dict = st.session_state[liked_key]

    st.markdown(
        f'<div class="step-head"><span class="step-num">1</span>'
        f"<span>Chọn {noun} bạn thích</span></div>",
        unsafe_allow_html=True,
    )

    genre_opts = ["Tất cả"] + genres_from_catalog(getattr(engine, "catalog", {}))
    if len(genre_opts) > 1:
        c1, c2 = st.columns([2.3, 1])
        with c1:
            query = st.text_input(
                "Tìm kiếm", placeholder=placeholder, key=f"q_{domain}"
            )
        with c2:
            genre = st.selectbox("Thể loại", genre_opts, key=f"g_{domain}")
    else:
        query = st.text_input("Tìm kiếm", placeholder=placeholder, key=f"q_{domain}")
        genre = "Tất cả"

    gfilter = None if genre == "Tất cả" else genre
    q = (query or "").strip()

    if q:
        results = search_catalog(engine, q, gfilter, limit=MAX_RESULTS)
        caption = f"{len(results)} {noun} khớp tìm kiếm"
        empty = f"Không tìm thấy {noun} nào khớp “{q}”. Thử từ khóa khác hoặc bỏ lọc thể loại."
    else:
        results = popular_catalog(engine, gfilter, limit=MAX_RESULTS)
        caption = f"{len(results)} {noun} được xem nhiều nhất"
        empty = f"Không có {noun} nào thuộc thể loại này."

    if not results:
        st.info(empty)
    else:
        n_more = " (cuộn để xem thêm)" if len(results) >= MAX_RESULTS else ""
        st.caption(f"{caption} · nhấn **+** để thêm vào danh sách{n_more}")
        with st.container(height=310, border=True, key=f"results_{domain}"):
            for iid, title, subtitle in results:
                sub = (subtitle or "").replace("|", " · ")
                row_l, row_r = st.columns([0.87, 0.13], vertical_alignment="center")
                with row_l:
                    st.markdown(
                        f'<div class="res-title">{esc(title)}</div>'
                        f'<div class="res-sub">{esc(sub[:90])}</div>',
                        unsafe_allow_html=True,
                    )
                with row_r:
                    if iid in liked:
                        st.button(
                            "✓", key=f"has_{domain}_{iid}", disabled=True,
                            help="Đã có trong danh sách",
                        )
                    elif st.button(
                        "＋", key=f"add_{domain}_{iid}", help=f"Thêm “{title}”"
                    ):
                        liked[iid] = engine.title(iid)
                        st.rerun()

    if liked:
        bar_l, bar_r = st.columns([0.72, 0.28], vertical_alignment="bottom")
        with bar_l:
            st.markdown(
                f'<div class="picked-bar"><span class="picked-count">'
                f"Đã chọn {len(liked)} {noun}</span>"
                f'<span class="picked-hint">nhấn ✕ để bỏ</span></div>',
                unsafe_allow_html=True,
            )
        with bar_r:
            if st.button(
                "Xóa hết", key=f"clear_{domain}", use_container_width=True
            ):
                st.session_state[liked_key] = {}
                st.rerun()

        with st.container(key=f"chips_{domain}"):
            items = list(liked.items())
            per_row = 3
            for start in range(0, len(items), per_row):
                row = items[start : start + per_row]
                cols = st.columns(per_row)
                for col, (iid, title) in zip(cols, row):
                    short = title if len(title) <= 26 else title[:25] + "…"
                    with col:
                        if st.button(
                            f"{short}  ✕",
                            key=f"rm_{domain}_{iid}",
                            help=f"Bỏ “{title}”",
                        ):
                            liked.pop(iid, None)
                            st.rerun()
    else:
        st.markdown(
            f'<div class="picked-bar"><span class="picked-count">'
            f"Chưa chọn {noun} nào</span></div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="picked-empty">Thêm ít nhất một {noun} ở trên để nhận '
            f"gợi ý cá nhân hóa.</div>",
            unsafe_allow_html=True,
        )


def render_rec_cards(recs, domain: str):
    kind = "Sách" if domain == "book" else "Phim"
    for i, r in enumerate(recs, 1):
        gens = (r.get("genres") or "").replace("|", " · ")
        expl = r.get("explanation") or ""
        snip = r.get("snippet") or ""
        ext = r.get("external_id") or ""
        evidence = r.get("evidence") or []
        faith = r.get("faithfulness")
        mode = r.get("generation_mode") or ""
        meta = gens if gens else (f"ASIN: {ext}" if ext else "")
        snip_html = (
            f'<div class="snippet">{snip[:180]}{"…" if len(snip)>180 else ""}</div>'
            if snip and domain == "book"
            else ""
        )
        why_html = ""
        if expl:
            extra = ""
            if faith is not None:
                extra += f" · faithfulness={float(faith):.2f}"
            if mode:
                extra += f" · mode={mode}"
            ev_html = ""
            if evidence:
                bullets = "".join(
                    f"<li>{str(e)[:140]}{'…' if len(str(e))>140 else ''}</li>"
                    for e in evidence[:2]
                )
                ev_html = f'<ul class="snippet" style="margin:6px 0 0 18px;">{bullets}</ul>'
            why_html = f'<div class="why">{expl}{extra}{ev_html}</div>'
        st.markdown(
            f"""
<div class="movie-card">
  <h4>{i}. [{kind}] {r.get('title', 'Untitled')}</h4>
  <div class="genres">{meta}</div>
  {snip_html}
  {why_html}
</div>
""",
            unsafe_allow_html=True,
        )


def domain_panel(domain: str, engine: DemoEngine, liked_key: str, label: str):
    """Shared UX for movies or books."""
    noun = "sách" if domain == "book" else "phim"

    if liked_key not in st.session_state:
        st.session_state[liked_key] = {}

    render_picker(domain, engine, liked_key)
    liked = st.session_state[liked_key]

    st.divider()
    st.markdown(
        f'<div class="step-head"><span class="step-num">2</span>'
        f"<span>Nhận gợi ý {noun}</span></div>",
        unsafe_allow_html=True,
    )

    n_show = st.select_slider(
        "Số lượng gợi ý", options=[5, 8, 10, 15], value=10, key=f"n_{domain}"
    )

    modes = [
        f"Theo {noun} tôi thích (khuyến nghị)",
        "Theo tài khoản có sẵn",
    ]
    if domain == "movie":
        modes.append("Từ sở thích đọc sách → phim")
    else:
        modes.append("Từ mô tả phim → sách")

    mode = st.radio(
        f"Cách gợi ý ({noun})",
        modes,
        horizontal=True,
        key=f"mode_{domain}",
    )

    if mode.startswith("Theo ") and "thích" in mode:
        if not liked:
            st.caption(f"Hãy chọn ít nhất 1 {noun} ở bước 1 để bật nút gợi ý.")
        if st.button(
            f"Nhận gợi ý {noun}",
            type="primary",
            use_container_width=True,
            disabled=not liked,
            key=f"rec_{domain}",
        ):
            seed_ids = list(liked.keys())
            with st.spinner(f"Đang tìm {noun} phù hợp…"):
                recs = engine.recommend_cold_start(seed_ids, top_k=n_show)
                liked_sum = [engine.title(i) for i in seed_ids[:5]]
                for r in recs:
                    try:
                        out = engine.model.explanation_gen.generate_explanation(
                            user_id=0,
                            item_id=r["item_id"],
                            rating_score=float(r["score"]),
                            item_type=engine.item_type,
                            liked_summaries=liked_sum,
                        )
                        if isinstance(out, dict):
                            r["explanation"] = out.get(
                                "explanation", r.get("explanation")
                            )
                            r["evidence"] = out.get("evidence", [])
                            r["faithfulness"] = out.get("faithfulness")
                            r["generation_mode"] = out.get("generation_mode")
                    except Exception:
                        pass
            st.markdown(f"**Gợi ý dựa trên {len(seed_ids)} {noun} bạn thích**")
            render_rec_cards(recs, domain)

    elif mode.startswith("Theo tài khoản"):
        users = engine.user_ids()
        if not users:
            st.warning("Checkpoint không có lịch sử user.")
        else:
            uid = st.selectbox(
                f"Hồ sơ ({noun})",
                users,
                format_func=lambda u: (
                    f"Hồ sơ #{u} ({len(engine.user_history(u))} đã tương tác)"
                ),
                index=min(5, max(0, len(users) - 1)),
                key=f"uid_{domain}",
            )
            with st.expander("Lịch sử gần đây"):
                for h in engine.user_history(uid, limit=8):
                    st.write(f"• {h['title']}")
            if st.button(
                "Gợi ý theo hồ sơ này",
                type="primary",
                use_container_width=True,
                key=f"rec_user_{domain}",
            ):
                with st.spinner("Đang xếp hạng…"):
                    recs = engine.recommend_for_user(
                        uid, top_k=n_show, with_explanation=True
                    )
                render_rec_cards(recs, domain)

    else:
        if domain == "movie":
            st.caption("Mô tả sách bạn thích — cầu nối ngữ nghĩa sang phim.")
            text = st.text_area(
                "Sở thích đọc",
                placeholder="Truyện trinh thám tâm lý\nGiả tưởng có rồng\nSci-fi vũ trụ",
                height=110,
                key="xd_books_text",
            )
            if st.button(
                "Gợi ý phim từ sách",
                type="primary",
                use_container_width=True,
                key="xd_b2m",
            ):
                lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
                if not lines:
                    st.warning("Nhập ít nhất một dòng.")
                else:
                    with st.spinner("Cầu nối sách → phim…"):
                        recs = engine.cross_domain_books_to_movies(lines, top_k=n_show)
                    render_rec_cards(recs, "movie")
        else:
            st.caption("Mô tả phim bạn thích — cầu nối ngữ nghĩa sang sách.")
            text = st.text_area(
                "Mô tả phim",
                placeholder="Phim trinh thám tội phạm\nEpic fantasy với phép thuật\nDu hành không gian",
                height=110,
                key="xd_movies_text",
            )
            if st.button(
                "Gợi ý sách từ phim",
                type="primary",
                use_container_width=True,
                key="xd_m2b",
            ):
                lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
                if not lines:
                    st.warning("Nhập ít nhất một dòng.")
                else:
                    with st.spinner("Cầu nối phim → sách…"):
                        recs = engine.cross_domain_movies_to_books_text(
                            lines, top_k=n_show
                        )
                    render_rec_cards(recs, "book")


def main():
    st.markdown(
        """
<div class="brand-wrap">
  <p class="brand">CineBridge</p>
  <p class="tagline">Gợi ý phim &amp; sách cá nhân hóa — kèm lý do rõ ràng.</p>
</div>
""",
        unsafe_allow_html=True,
    )

    ckpts = list_checkpoints()
    if not ckpts:
        st.error("Chưa có checkpoint. Chạy `python scripts/run_full_training.py`.")
        st.stop()

    movie_ckpt = pick_checkpoint("movie", ckpts)
    book_ckpt = pick_checkpoint("book", ckpts)

    with st.expander("Gặp lỗi? Tải lại model", expanded=False):
        if st.button("Clear cache"):
            load_engine.clear()
            st.cache_resource.clear()
            st.rerun()
        st.caption(f"Phim: `{movie_ckpt.name if movie_ckpt else '—'}`")
        st.caption(f"Sách: `{book_ckpt.name if book_ckpt else '—'}`")

    domain_label = st.radio(
        "Chọn mục",
        ["🎬 Phim", "📚 Sách"],
        horizontal=True,
        key="active_domain",
        label_visibility="collapsed",
    )

    if domain_label.endswith("Phim"):
        if not movie_ckpt:
            st.error("Không tìm thấy checkpoint phim (movies_* / movielens_*).")
        else:
            try:
                engine = load_engine(str(movie_ckpt), "movie", APP_CACHE_VER)
                domain_panel("movie", engine, "liked_movies", "Phim")
            except Exception as e:
                st.error(f"Lỗi tải model phim: {e}")
    else:
        if not book_ckpt:
            st.error(
                "Không tìm thấy checkpoint sách. "
                "Cần file `amazon_books_mf_sem.pt` "
                "(chạy train `--dataset books`)."
            )
        else:
            try:
                engine = load_engine(str(book_ckpt), "book", APP_CACHE_VER)
                domain_panel("book", engine, "liked_books", "Sách")
            except Exception as e:
                st.error(f"Lỗi tải model sách: {e}")


if __name__ == "__main__":
    main()
