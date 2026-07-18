"""
Cross-domain semantic bridge demo: books <-> movies in a shared embedding space.
Works with synthetic metadata if real datasets are absent.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
from models.llm_semantic_bridge import LLMSemanticBridge


SAMPLE_BOOKS = {
    0: "A dark fantasy epic about a reluctant hero fighting an ancient dragon. Themes: courage, destiny, magic.",
    1: "A cozy mystery set in a small English village bakery. Themes: friendship, secrets, humor.",
    2: "Hard science fiction exploring AI consciousness and space colonization. Themes: technology, ethics, survival.",
    3: "Romance novel about two rival chefs falling in love in Paris. Themes: love, food, rivalry.",
}

SAMPLE_MOVIES = {
    0: "The Lord of the Rings: fantasy adventure with hobbits, wizards, and a powerful ring. Genres: Adventure|Fantasy",
    1: "Knives Out: witty murder mystery in a wealthy family estate. Genres: Comedy|Crime|Mystery",
    2: "Interstellar: astronauts travel through a wormhole to save humanity. Genres: Adventure|Drama|Sci-Fi",
    3: "Julie & Julia: culinary journey and romance inspired by Julia Child. Genres: Biography|Drama|Romance",
}


def main():
    device = "cpu"
    try:
        import torch

        if torch.cuda.is_available():
            device = "cuda"
    except Exception:
        pass

    print(f"Building semantic bridge on {device}...")
    bridge = LLMSemanticBridge(device=device, lazy_load=False)

    book_ids, book_texts = zip(*SAMPLE_BOOKS.items())
    movie_ids, movie_texts = zip(*SAMPLE_MOVIES.items())
    bridge.encode_items_batch(list(book_ids), list(book_texts), "book")
    bridge.encode_items_batch(list(movie_ids), list(movie_texts), "movie")

    book_to_movie = []
    print("\n=== Book -> Movie (cross-domain) ===")
    for bid, text in SAMPLE_BOOKS.items():
        hits = bridge.find_semantic_similar_items(bid, "book", top_k=2, cross_domain=True)
        print(f"\nBook[{bid}]: {text[:60]}...")
        hit_rows = []
        for mid, score in hits:
            print(f"  -> Movie[{mid}] sim={score:.3f}: {SAMPLE_MOVIES[mid][:70]}...")
            hit_rows.append({"movie_id": mid, "similarity": float(score), "title": SAMPLE_MOVIES[mid]})
        book_to_movie.append({"book_id": bid, "text": text, "hits": hit_rows})

    print("\n=== User liked fantasy book -> movie recommendations ===")
    recs = bridge.recommend_cross_domain([0], source_type="book", top_k=3)
    user_recs = []
    for mid, score in recs:
        print(f"  Movie[{mid}] score={score:.3f}: {SAMPLE_MOVIES[mid]}")
        user_recs.append({"movie_id": mid, "score": float(score), "title": SAMPLE_MOVIES[mid]})

    print("\n=== Pairwise cross-domain similarity matrix ===")
    print("     ", " ".join(f"M{i}" for i in SAMPLE_MOVIES))
    matrix = {}
    for bid in SAMPLE_BOOKS:
        row_vals = [float(bridge.cross_domain_similarity(bid, mid)) for mid in SAMPLE_MOVIES]
        row = [f"{v:.2f}" for v in row_vals]
        print(f"B{bid}: ", " ".join(row))
        matrix[str(bid)] = {str(mid): row_vals[i] for i, mid in enumerate(SAMPLE_MOVIES)}

    out_dir = Path(config.RESULTS_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "cross_domain.json"
    payload = {
        "device": device,
        "book_to_movie": book_to_movie,
        "user_liked_book_0_recs": user_recs,
        "similarity_matrix": matrix,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
