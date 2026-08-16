"""
RAG explanation quality demo: lexical faithfulness + ROUGE-L (+ optional BERTScore).

Usage:
  python scripts/eval_rag_demo.py
  python scripts/eval_rag_demo.py --n_users 5 --top_k 5 --bertscore
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
from models.hybrid_recommender import HybridRecommender
from utils.explanation_metrics import (
    bertscore_f1,
    explanation_quality_bundle,
    rouge_l_against_evidence,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="")
    parser.add_argument("--n_users", type=int, default=3)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--bertscore", action="store_true", default=False)
    args = parser.parse_args()

    if args.ckpt:
        ckpt = Path(args.ckpt)
    else:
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
    if hasattr(model.explanation_gen, "use_generator"):
        model.explanation_gen.use_generator = bool(config.USE_RAG_GENERATOR)
        model.explanation_gen.generator_name = config.EXPLANATION_MODEL

    users = sorted(model.user_item_history.keys())
    if not users:
        print("No users with history")
        return 1
    # Spread sample across user id range
    step = max(1, len(users) // (args.n_users + 1))
    sample_users = [users[min(i * step, len(users) - 1)] for i in range(1, args.n_users + 1)]

    all_rows = []
    hyps, refs = [], []
    metric_acc = {"lexical_faithfulness": [], "rouge_l_f1": [], "rouge_l_vs_joined": []}

    for uid in sample_users:
        recs = model.recommend_with_explanations(uid, top_k=args.top_k)
        user_rows = []
        for r in recs:
            evidence = r.get("evidence") or []
            if evidence and isinstance(evidence[0], dict):
                evidence_texts = [e.get("text", "") for e in evidence]
            else:
                evidence_texts = [str(e) for e in evidence]

            faith = float(r.get("faithfulness") or 0.0)
            bundle = explanation_quality_bundle(
                r.get("explanation") or "",
                evidence_texts,
                faith,
            )
            for k in metric_acc:
                metric_acc[k].append(bundle[k])

            hyps.append(r.get("explanation") or "")
            refs.append(" ".join(evidence_texts) if evidence_texts else "empty")

            row = {
                "item_id": r["item_id"],
                "score": r["score"],
                "generation_mode": r.get("generation_mode"),
                **bundle,
                "explanation": r.get("explanation"),
                "evidence": evidence_texts[:2],
            }
            user_rows.append(row)
            print("-" * 60)
            print(
                f"user={uid} item={r['item_id']} mode={r.get('generation_mode')} "
                f"faith={bundle['lexical_faithfulness']:.3f} "
                f"rougeL={bundle['rouge_l_f1']:.3f}"
            )
            print(r.get("explanation"))
        all_rows.append({"user_id": uid, "recs": user_rows})

    summary = {
        k: (sum(v) / len(v) if v else 0.0) for k, v in metric_acc.items()
    }
    if args.bertscore:
        bs = bertscore_f1(hyps, refs, device=config.DEVICE)
        summary["bertscore_f1"] = bs
        print(f"BERTScore F1 (mean)={bs}")
    else:
        summary["bertscore_f1"] = None
        summary["bertscore_note"] = "Pass --bertscore to compute (requires bert-score)."

    out = {
        "checkpoint": str(ckpt),
        "summary": summary,
        "users": all_rows,
    }
    dest = Path(config.RESULTS_DIR) / "rag_demo.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSummary: {json.dumps(summary, indent=2)}")
    print(f"Wrote {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
