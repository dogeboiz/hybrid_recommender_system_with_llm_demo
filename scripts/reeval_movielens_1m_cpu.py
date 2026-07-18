"""Re-eval MovieLens-1M checkpoints (CPU)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config

config.DEVICE = "cpu"

from scripts.reeval_defense import eval_ckpt, load_movies


def main():
    processor, evaluator = load_movies(ROOT / "data" / "movielens_1m")
    ckpt_dir = ROOT / "models" / "checkpoints"
    out = {}
    for name in ["mf", "mf_sem", "lightgcn", "lightgcn_sem"]:
        ckpt = ckpt_dir / f"movielens_1m_{name}.pt"
        if not ckpt.exists():
            print(f"skip missing {ckpt.name}", flush=True)
            continue
        print(f"=== {name} ===", flush=True)
        try:
            m = eval_ckpt(ckpt, evaluator, n_users=500)
            out[name] = m
            w = m["sampled_100neg"]["warm"]
            c = m["full_catalog"]["cold"]
            print(
                f"  warm@100neg NDCG@10={w.get('ndcg@10', 0):.4f} "
                f"HR@10={w.get('hit_rate@10', 0):.4f}",
                flush=True,
            )
            print(
                f"  cold@cand   NDCG@10={c.get('ndcg@10', 0):.4f} "
                f"HR@10={c.get('hit_rate@10', 0):.4f}",
                flush=True,
            )
        except Exception as e:
            print(f"FAIL {name}: {e}", flush=True)
    dest = ROOT / "output" / "results" / "defense_movielens_1m.json"
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {dest}", flush=True)


if __name__ == "__main__":
    main()
