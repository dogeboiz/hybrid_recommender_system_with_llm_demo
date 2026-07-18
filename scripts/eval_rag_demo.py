"""
Quick RAG faithfulness demo on a loaded checkpoint (movies_mf_sem by default).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
from models.hybrid_recommender import HybridRecommender


def main():
    ckpt = ROOT / "models" / "checkpoints" / "movies_mf_sem.pt"
    if not ckpt.exists():
        ckpt = ROOT / "models" / "checkpoints" / "movielens_mf_sem.pt"
    if not ckpt.exists():
        print("No checkpoint found")
        return 1

    model = HybridRecommender.from_checkpoint(
        str(ckpt),
        device=config.DEVICE,
        use_rag=True,
        encoder_name=config.LLM_ENCODER_NAME,
    )
    # Ensure generator matches config
    if hasattr(model.explanation_gen, "use_generator"):
        model.explanation_gen.use_generator = bool(config.USE_RAG_GENERATOR)
        model.explanation_gen.generator_name = config.EXPLANATION_MODEL

    # Pick a user with history
    users = sorted(model.user_item_history.keys())
    uid = users[len(users) // 3]
    recs = model.recommend_with_explanations(uid, top_k=5)
    rows = []
    for r in recs:
        rows.append(
            {
                "item_id": r["item_id"],
                "score": r["score"],
                "generation_mode": r.get("generation_mode"),
                "faithfulness": r.get("faithfulness"),
                "explanation": r.get("explanation"),
                "evidence": (r.get("evidence") or [])[:2],
            }
        )
        print("-" * 60)
        print(f"item={r['item_id']} score={r['score']:.3f} mode={r.get('generation_mode')}")
        print(f"faithfulness={r.get('faithfulness'):.3f}")
        print(r.get("explanation"))

    out = Path(config.RESULTS_DIR) / "rag_demo.json"
    out.write_text(
        json.dumps({"user_id": uid, "recs": rows}, indent=2), encoding="utf-8"
    )
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
