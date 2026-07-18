"""Evaluate RAG faithfulness on a small synthetic corpus."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.explanation_generator import ExplanationGenerator


def main():
    device = "cpu"
    try:
        import torch

        if torch.cuda.is_available():
            device = "cuda"
    except Exception:
        pass

    gen = ExplanationGenerator(device=device, use_generator=False, rag_top_k=3)
    items = {
        0: "Inception is a sci-fi thriller about dream invasion and layered realities.",
        1: "The Notebook is a romantic drama about enduring love across decades.",
        2: "Mad Max: Fury Road is a post-apocalyptic action chase across the desert.",
    }
    for iid, text in items.items():
        gen.add_item_context(iid, text, item_type="movie")
    gen.add_user_profile(0, "likes mind-bending science fiction and complex plots")
    gen.build_index()

    scores = []
    for iid in items:
        out = gen.generate_explanation(
            user_id=0,
            item_id=iid,
            rating_score=4.2,
            item_type="movie",
            liked_summaries=["loved complex sci-fi narratives"],
        )
        scores.append(out["faithfulness"])
        print(f"\nItem {iid}")
        print("Explanation:", out["explanation"][:300])
        print("Faithfulness:", round(out["faithfulness"], 3))
        print("Evidence snippets:", len(out["evidence"]))

    print(f"\nMean faithfulness: {sum(scores)/len(scores):.3f}")


if __name__ == "__main__":
    main()
