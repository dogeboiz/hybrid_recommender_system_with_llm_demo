"""
RAG faithfulness demo — FAISS retrieve + citation overlap metric.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
from models.llm_semantic_bridge import LLMSemanticBridge
from rag.explanation_generator import ExplanationGenerator


def main():
    device = config.DEVICE
    bridge = LLMSemanticBridge(config.LLM_ENCODER_NAME, device=device)
    movies = {
        0: "Inception - mind-bending sci-fi thriller about dreams within dreams",
        1: "The Matrix - cyberpunk action about simulated reality and free will",
        2: "Interstellar - space exploration love and relativity through a wormhole",
        3: "The Dark Knight - crime thriller batman joker chaos in gotham",
        4: "La La Land - romantic musical about artists chasing dreams in LA",
    }
    bridge.encode_items_batch(list(movies.keys()), list(movies.values()), "movie")

    gen = ExplanationGenerator(
        encoder_name=config.LLM_ENCODER_NAME,
        generator_name=config.EXPLANATION_MODEL,
        device=device,
        use_generator=False,  # template + evidence; set True to use GPT-2
    )
    for iid, txt in movies.items():
        gen.add_item_context(iid, txt, "movie")
    gen.build_index()

    results = []
    scores = []
    for uid, liked, target in [
        (0, [0], 1),
        (1, [2], 0),
        (2, [4], 4),
        (3, [3], 3),
    ]:
        liked_sum = [movies[i] for i in liked]
        out = gen.generate_explanation(
            uid, target, 0.85, "movie", liked_summaries=liked_sum
        )
        expl = out["explanation"] if isinstance(out, dict) else out
        faith = out.get("faithfulness") if isinstance(out, dict) else None
        evidence = gen.retrieve(
            f"User liked: {liked_sum[0]} | Candidate: {movies[target]}", top_k=3
        )
        ev_texts = [t for t, _, _ in evidence] + [movies[target]]
        if faith is None:
            faith = ExplanationGenerator.faithfulness_score(expl, ev_texts)
        scores.append(faith)
        results.append(
            {
                "user": uid,
                "target": movies[target],
                "explanation": expl,
                "faithfulness": faith,
                "n_evidence": len(evidence),
            }
        )
        print(f"\nTarget: {movies[target]}")
        print(f"Explanation: {expl[:300]}...")
        print(f"Faithfulness: {faith:.3f}")

    mean_f = sum(scores) / len(scores)
    print(f"\nMean faithfulness: {mean_f:.3f}")
    out_dir = Path(config.RESULTS_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "rag_faithfulness.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"mean_faithfulness": mean_f, "cases": results}, f, indent=2)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
