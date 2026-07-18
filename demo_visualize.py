"""
ILLUSTRATIVE visualization only.

WARNING: Figures and metrics produced here are SYNTHETIC / DEMO.
Do NOT cite them as experimental results in the thesis.
Run train/train_hybrid.py for real metrics -> output/results/*.json
"""
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

plt.rcParams["figure.figsize"] = (12, 8)
sns.set_style("whitegrid")


def create_model_architecture_diagram(output_path: Path):
    fig, ax = plt.subplots(figsize=(14, 10))
    ax.axis("off")
    positions = {
        "Hybrid Recommender": (0.5, 0.92),
        "MF / LightGCN + Semantic Fusion": (0.25, 0.7),
        "Shared Semantic Bridge": (0.75, 0.7),
        "FAISS RAG Explainer": (0.75, 0.45),
        "BPR Training": (0.25, 0.45),
        "Cross-domain Retrieval": (0.5, 0.25),
    }
    for name, (x, y) in positions.items():
        color = "lightgreen" if name.startswith("Hybrid") else "lightblue"
        ax.text(
            x,
            y,
            name,
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.4", facecolor=color, edgecolor="black"),
            fontsize=11,
            weight="bold",
        )
    ax.set_title(
        "Architecture (illustrative) — not experimental results",
        fontsize=14,
        weight="bold",
    )
    plt.tight_layout()
    plt.savefig(output_path / "model_architecture.png", dpi=200, bbox_inches="tight")
    plt.close()
    print("[illustrative] model_architecture.png")


def plot_placeholder_curves(output_path: Path):
    fig, ax = plt.subplots(figsize=(10, 6))
    xs = np.arange(1, 21)
    ys = 0.5 * np.exp(-xs / 6) + 0.05
    ax.plot(xs, ys, label="Synthetic BPR loss (NOT real)")
    ax.set_title("ILLUSTRATIVE training curve — do not cite")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_path / "training_curves.png", dpi=200, bbox_inches="tight")
    plt.close()
    print("[illustrative] training_curves.png")


def main():
    print("=" * 60)
    print("DEMO VISUALIZE — ILLUSTRATIVE ONLY")
    print("Real experiments: python train/train_hybrid.py")
    print("=" * 60)
    create_model_architecture_diagram(OUTPUT_DIR)
    plot_placeholder_curves(OUTPUT_DIR)
    info = {
        "warning": "illustrative_only",
        "real_results_path": "output/results/experiment_movies.json",
    }
    (OUTPUT_DIR / "model_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("Done.")


if __name__ == "__main__":
    main()
