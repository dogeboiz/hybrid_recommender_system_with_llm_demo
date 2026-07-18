import json
from pathlib import Path


def show_experiment(path: Path):
    if not path.exists():
        print("missing", path)
        return
    d = json.loads(path.read_text(encoding="utf-8"))
    print("====", path.name, "====")
    key = next(iter(d))
    block = d[key]
    print("stats:", block.get("stats"))
    for m in block.get("models", []):
        w = m["metrics"].get("warm", {})
        c = m["metrics"].get("cold", {})
        print(
            f"{m['name']}: warm NDCG={w.get('ndcg@10', 0):.4f} HR={w.get('hit_rate@10', 0):.4f} "
            f"| cold NDCG={c.get('ndcg@10', 0):.4f} HR={c.get('hit_rate@10', 0):.4f}"
        )


def show_defense(path: Path):
    if not path.exists():
        print("missing", path)
        return
    d = json.loads(path.read_text(encoding="utf-8"))
    print("====", path.name, "(100-neg warm + cold candidates) ====")
    for name, m in d.items():
        w = m.get("sampled_100neg", {}).get("warm", {})
        c = m.get("full_catalog", {}).get("cold", {})
        print(
            f"{name}: warm NDCG={w.get('ndcg@10', 0):.4f} HR={w.get('hit_rate@10', 0):.4f} "
            f"| cold NDCG={c.get('ndcg@10', 0):.4f} HR={c.get('hit_rate@10', 0):.4f}"
        )


if __name__ == "__main__":
    root = Path("output/results")
    show_defense(root / "defense_movielens.json")
    show_experiment(root / "experiment_movielens.json")
    show_experiment(root / "experiment_movielens_1m.json")
    show_experiment(root / "experiment_amazon_books.json")
