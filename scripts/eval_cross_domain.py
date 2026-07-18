"""
Cross-domain semantic bridge evaluation (books <-> movies).

Since MovieLens and Amazon Books have no shared users, we evaluate
retrieval quality with pseudo-labels from genre/keyword overlap:
  - For each book, positive movies = those with Jaccard(token set) >= threshold
    OR curated theme keywords.
Metrics: HR@K, NDCG@K, MRR on the retrieved movie list.
Also reports mean cosine of top-1 hit.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

import config
from models.llm_semantic_bridge import LLMSemanticBridge
from utils.metrics import hit_rate_at_k, ndcg_at_k


THEME_KEYWORDS = {
    "fantasy": {"fantasy", "magic", "dragon", "wizard", "elf", "quest"},
    "scifi": {"sci-fi", "scifi", "space", "alien", "robot", "ai", "future"},
    "romance": {"romance", "love", "wedding", "relationship"},
    "mystery": {"mystery", "murder", "crime", "detective", "thriller"},
    "comedy": {"comedy", "funny", "humor", "humour"},
    "war": {"war", "battle", "military", "soldier"},
    "horror": {"horror", "ghost", "vampire", "zombie"},
}


def tokenize(text: str) -> Set[str]:
    return set(re.findall(r"[a-z0-9]+", (text or "").lower()))


def themes_of(text: str) -> Set[str]:
    toks = tokenize(text)
    found = set()
    for name, kws in THEME_KEYWORDS.items():
        if toks & kws:
            found.add(name)
    # also match genre tokens like Adventure|Fantasy
    for g in re.findall(r"[A-Za-z]+", text or ""):
        gl = g.lower()
        for name, kws in THEME_KEYWORDS.items():
            if gl in kws or gl == name:
                found.add(name)
    return found


def jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def load_movie_texts(limit: int = 800) -> Dict[int, str]:
    from data_processing.movie_data import MovieLensDataProcessor

    p = MovieLensDataProcessor(str(ROOT / "data" / "movielens"))
    p.load_data()
    p.preprocess(config.MIN_RATINGS_PER_USER, config.MIN_RATINGS_PER_ITEM)
    out = {}
    for iid, text in p.iter_item_metadata():
        out[int(iid)] = text
        if len(out) >= limit:
            break
    return out


def load_book_texts(limit: int = 400) -> Dict[int, str]:
    books = ROOT / "data" / "amazon_books.jsonl"
    if not books.exists():
        return {}
    from data_processing.book_data import AmazonBooksDataProcessor

    p = AmazonBooksDataProcessor(str(books), max_rows=120000)
    p.load_data()
    p.preprocess(config.MIN_RATINGS_PER_USER, config.MIN_RATINGS_PER_ITEM)
    out = {}
    for iid, text in p.iter_item_metadata():
        out[int(iid)] = text
        if len(out) >= limit:
            break
    return out


def positives_for_book(book_text: str, movies: Dict[int, str], min_jac: float = 0.04) -> Set[int]:
    bt = themes_of(book_text)
    btok = tokenize(book_text)
    pos = set()
    for mid, mtext in movies.items():
        mt = themes_of(mtext)
        if bt and (bt & mt):
            pos.add(mid)
            continue
        if jaccard(btok, tokenize(mtext)) >= min_jac:
            pos.add(mid)
    return pos


def mrr(pred: List[int], truth: Set[int]) -> float:
    for i, item in enumerate(pred):
        if item in truth:
            return 1.0 / (i + 1)
    return 0.0


def evaluate(bridge: LLMSemanticBridge, books: Dict[int, str], movies: Dict[int, str], k: int = 10):
    hrs, ndcgs, mrrs, top1 = [], [], [], []
    n_with_pos = 0
    for bid, btext in books.items():
        truth = positives_for_book(btext, movies)
        if not truth:
            continue
        n_with_pos += 1
        hits = bridge.find_semantic_similar_items(bid, "book", top_k=k, cross_domain=True)
        pred = [int(i) for i, _ in hits]
        scores = [float(s) for _, s in hits]
        hrs.append(hit_rate_at_k(pred, truth, k))
        ndcgs.append(ndcg_at_k(pred, truth, k))
        mrrs.append(mrr(pred, truth))
        if scores:
            top1.append(scores[0])
    return {
        "n_books_eval": n_with_pos,
        "n_movies": len(movies),
        "hr@10": float(np.mean(hrs)) if hrs else 0.0,
        "ndcg@10": float(np.mean(ndcgs)) if ndcgs else 0.0,
        "mrr": float(np.mean(mrrs)) if mrrs else 0.0,
        "mean_top1_cosine": float(np.mean(top1)) if top1 else 0.0,
    }


def main():
    device = config.DEVICE
    print(f"Device: {device}")
    movies = load_movie_texts(800)
    books = load_book_texts(400)
    if not movies or not books:
        print("Missing movie/book data; falling back to toy samples.")
        from examples.cross_domain_demo import SAMPLE_BOOKS, SAMPLE_MOVIES

        books = dict(SAMPLE_BOOKS)
        movies = dict(SAMPLE_MOVIES)

    bridge = LLMSemanticBridge(device=device, lazy_load=False)
    bridge.encode_items_batch(list(books.keys()), list(books.values()), "book", batch_size=64)
    bridge.encode_items_batch(list(movies.keys()), list(movies.values()), "movie", batch_size=64)

    metrics = evaluate(bridge, books, movies, k=10)
    print(json.dumps(metrics, indent=2))

    # Qualitative examples
    examples = []
    for bid in list(books.keys())[:5]:
        hits = bridge.find_semantic_similar_items(bid, "book", top_k=3, cross_domain=True)
        examples.append(
            {
                "book_id": bid,
                "book": books[bid][:160],
                "hits": [
                    {"movie_id": int(i), "score": float(s), "movie": movies[int(i)][:120]}
                    for i, s in hits
                    if int(i) in movies
                ],
            }
        )

    out = {
        "protocol": (
            "Pseudo-label positives = movies sharing theme keywords or "
            "Jaccard token overlap >= 0.04 with the book text. "
            "No shared users between domains."
        ),
        "metrics": metrics,
        "examples": examples,
    }
    dest = Path(config.RESULTS_DIR) / "cross_domain_metrics.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {dest}")


if __name__ == "__main__":
    main()
