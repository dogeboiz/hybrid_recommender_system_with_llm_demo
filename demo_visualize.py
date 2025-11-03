"""
Script demo để tạo các sơ đồ/mô hình mà không cần dataset
Chỉ tạo visualizations từ model giả lập
"""
from models.matrix_factorization import MatrixFactorization
from models.hybrid_recommender import HybridRecommender
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
import sys

sys.path.append(str(Path(__file__).parent))


# Cấu hình matplotlib
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10
sns.set_style("whitegrid")

# Tạo folder output
OUTPUT_DIR = Path('output')
OUTPUT_DIR.mkdir(exist_ok=True)


def create_model_architecture_diagram(output_path: Path):
    """Tạo sơ đồ kiến trúc model"""
    fig, ax = plt.subplots(figsize=(14, 10))
    ax.axis('off')

    # Vị trí các thành phần
    positions = {
        "Hybrid Recommender System": (0.5, 0.9),
        "Collaborative Filtering\n(Matrix Factorization)": (0.25, 0.7),
        "LLM Semantic Bridge": (0.75, 0.7),
        "RAG Pipeline": (0.75, 0.5),
        "User Embeddings": (0.1, 0.5),
        "Item Embeddings": (0.1, 0.3),
        "Metadata Processing": (0.5, 0.3),
        "Explanation Generator": (0.9, 0.3)
    }

    # Vẽ các thành phần
    boxes = {}
    for comp, pos in positions.items():
        x, y = pos
        bbox = dict(boxstyle="round,pad=0.3", facecolor="lightblue",
                    edgecolor="black", linewidth=2)
        if comp == "Hybrid Recommender System":
            bbox['facecolor'] = "lightgreen"
            bbox['linewidth'] = 3

        text = ax.text(x, y, comp, ha='center', va='center',
                       bbox=bbox, fontsize=10, weight='bold')
        boxes[comp] = (x, y)

    # Vẽ các mũi tên kết nối
    arrows = [
        ("Hybrid Recommender System",
         "Collaborative Filtering\n(Matrix Factorization)"),
        ("Hybrid Recommender System", "LLM Semantic Bridge"),
        ("Hybrid Recommender System", "RAG Pipeline"),
        ("Collaborative Filtering\n(Matrix Factorization)", "User Embeddings"),
        ("Collaborative Filtering\n(Matrix Factorization)", "Item Embeddings"),
        ("LLM Semantic Bridge", "Metadata Processing"),
        ("RAG Pipeline", "Explanation Generator"),
        ("Metadata Processing", "LLM Semantic Bridge"),
    ]

    for start, end in arrows:
        if start in boxes and end in boxes:
            x1, y1 = boxes[start]
            x2, y2 = boxes[end]
            ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                        arrowprops=dict(arrowstyle='->', lw=2, color='darkblue'))

    ax.set_title("Kien truc Hybrid Recommender System",
                 fontsize=16, weight='bold', pad=20)

    plt.tight_layout()
    plt.savefig(output_path / 'model_architecture.png',
                dpi=300, bbox_inches='tight')
    plt.close()
    print(
        f"[+] Da tao so do kien truc: {output_path / 'model_architecture.png'}")


def plot_training_curves(output_path: Path):
    """Vẽ biểu đồ training loss giả lập"""
    fig, ax = plt.subplots(figsize=(10, 6))

    epochs = 20
    # Giả lập loss curve
    losses = [0.5 * np.exp(-i/5) + 0.1 + np.random.normal(0, 0.02)
              for i in range(epochs)]

    epochs_range = range(1, epochs + 1)
    ax.plot(epochs_range, losses, 'b-', linewidth=2, label='Training Loss')
    ax.scatter(epochs_range, losses, c='blue', s=30, zorder=5)

    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_title('Training Loss Curve (Demo)', fontsize=14, weight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path / 'training_curves.png',
                dpi=300, bbox_inches='tight')
    plt.close()
    print(
        f"[+] Da tao bieu do training: {output_path / 'training_curves.png'}")


def plot_evaluation_metrics(output_path: Path):
    """Vẽ biểu đồ evaluation metrics giả lập"""
    # Metrics giả lập
    metrics = {
        'precision@5': 0.1250,
        'precision@10': 0.1000,
        'recall@5': 0.0500,
        'recall@10': 0.0800,
        'ndcg@5': 0.1250,
        'ndcg@10': 0.1500,
        'hit_rate@5': 0.6000,
        'hit_rate@10': 0.8000,
    }

    ranking_metrics = {k: v for k, v in metrics.items() if '@' in k}

    if ranking_metrics:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # Biểu đồ cột cho ranking metrics
        metric_names = list(ranking_metrics.keys())
        metric_values = list(ranking_metrics.values())

        axes[0].barh(metric_names, metric_values, color='steelblue', alpha=0.7)
        axes[0].set_xlabel('Value', fontsize=12)
        axes[0].set_title('Ranking Metrics', fontsize=14, weight='bold')
        axes[0].grid(True, alpha=0.3, axis='x')

        # Thêm giá trị trên các cột
        for i, (name, val) in enumerate(zip(metric_names, metric_values)):
            axes[0].text(val + 0.01, i, f'{val:.4f}', va='center', fontsize=9)

        # Biểu đồ so sánh metrics theo K
        k_values = sorted(set([int(k.split('@')[1])
                          for k in metric_names if '@' in k]))
        metric_types = sorted(set([k.split('@')[0]
                              for k in metric_names if '@' in k]))

        x = np.arange(len(k_values))
        width = 0.35

        for i, metric_type in enumerate(metric_types):
            values = [ranking_metrics.get(
                f'{metric_type}@{k}', 0) for k in k_values]
            offset = (i - len(metric_types)/2 + 0.5) * width
            axes[1].bar(x + offset, values, width,
                        label=metric_type, alpha=0.7)

        axes[1].set_xlabel('K', fontsize=12)
        axes[1].set_ylabel('Value', fontsize=12)
        axes[1].set_title('Metrics vs K', fontsize=14, weight='bold')
        axes[1].set_xticks(x)
        axes[1].set_xticklabels([f'@{k}' for k in k_values])
        axes[1].legend()
        axes[1].grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        plt.savefig(output_path / 'evaluation_metrics.png',
                    dpi=300, bbox_inches='tight')
        plt.close()
        print(
            f"[+] Da tao bieu do metrics: {output_path / 'evaluation_metrics.png'}")


def visualize_model_structure(output_path: Path):
    """Visualize cấu trúc model giả lập"""
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.axis('off')

    # Thông tin model giả lập
    info_text = """
    Hybrid Recommender Model Structure
    
    Model Components:
    • Collaborative Filtering (Matrix Factorization)
      - User Embeddings: 1000 users × 50 dimensions
      - Item Embeddings: 500 items × 50 dimensions
      - User Bias: 1000 × 1
      - Item Bias: 500 × 1
    
    • LLM Semantic Bridge: Enabled
    • RAG Pipeline: Enabled
    
    Total Parameters:
    - Total: 75,500
    - Trainable: 75,500
    
    Embedding Dimensions:
    - CF Embedding Dim: 50
    """

    ax.text(0.5, 0.5, info_text, ha='center', va='center',
            fontsize=11, family='monospace',
            bbox=dict(boxstyle="round,pad=1", facecolor="lightyellow", edgecolor="black"))

    ax.set_title("Model Structure Overview",
                 fontsize=16, weight='bold', pad=20)

    plt.tight_layout()
    plt.savefig(output_path / 'model_structure.png',
                dpi=300, bbox_inches='tight')
    plt.close()
    print(
        f"[+] Da tao so do cau truc model: {output_path / 'model_structure.png'}")


def create_embedding_visualization(output_path: Path, n_samples: int = 100):
    """Visualize embeddings bằng PCA giả lập"""
    try:
        from sklearn.decomposition import PCA

        # Tạo embeddings giả lập
        np.random.seed(42)
        item_embeddings = np.random.randn(500, 50)
        user_embeddings = np.random.randn(1000, 50)

        # Sample
        n_items = min(n_samples, len(item_embeddings))
        n_users = min(n_samples, len(user_embeddings))

        item_sample = item_embeddings[:n_items]
        user_sample = user_embeddings[:n_users]

        # PCA để giảm chiều xuống 2D
        pca = PCA(n_components=2)
        item_2d = pca.fit_transform(item_sample)
        user_2d = pca.fit_transform(user_sample)

        # Vẽ biểu đồ
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # Item embeddings
        axes[0].scatter(item_2d[:, 0], item_2d[:, 1],
                        alpha=0.6, c='steelblue', s=30)
        axes[0].set_title('Item Embeddings (PCA 2D)',
                          fontsize=12, weight='bold')
        axes[0].set_xlabel('PC1')
        axes[0].set_ylabel('PC2')
        axes[0].grid(True, alpha=0.3)

        # User embeddings
        axes[1].scatter(user_2d[:, 0], user_2d[:, 1],
                        alpha=0.6, c='coral', s=30)
        axes[1].set_title('User Embeddings (PCA 2D)',
                          fontsize=12, weight='bold')
        axes[1].set_xlabel('PC1')
        axes[1].set_ylabel('PC2')
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(output_path / 'embeddings_visualization.png',
                    dpi=300, bbox_inches='tight')
        plt.close()
        print(
            f"[+] Da tao visualization embeddings: {output_path / 'embeddings_visualization.png'}")
    except Exception as e:
        print(f"[!] Khong the tao embedding visualization: {e}")


def save_model_info(output_path: Path):
    """Lưu thông tin model vào file JSON"""
    model_info = {
        'n_users': 1000,
        'n_items': 500,
        'use_llm': True,
        'use_rag': True,
        'device': 'cpu',
        'cf_embedding_dim': 50,
        'total_parameters': 75500,
        'metrics': {
            'precision@5': 0.1250,
            'precision@10': 0.1000,
            'recall@5': 0.0500,
            'recall@10': 0.0800,
            'ndcg@5': 0.1250,
            'ndcg@10': 0.1500,
            'hit_rate@5': 0.6000,
            'hit_rate@10': 0.8000,
        }
    }

    with open(output_path / 'model_info.json', 'w', encoding='utf-8') as f:
        json.dump(model_info, f, indent=2, ensure_ascii=False)

    print(f"[+] Da luu thong tin model: {output_path / 'model_info.json'}")


def main():
    """Tạo tất cả visualizations demo"""
    print("="*60)
    print("TAO CAC SO DO VA MO HINH (DEMO)")
    print("="*60)

    create_model_architecture_diagram(OUTPUT_DIR)
    visualize_model_structure(OUTPUT_DIR)
    plot_training_curves(OUTPUT_DIR)
    plot_evaluation_metrics(OUTPUT_DIR)
    create_embedding_visualization(OUTPUT_DIR)
    save_model_info(OUTPUT_DIR)

    print("\n" + "="*60)
    print("[+] HOAN TAT!")
    print(f"[*] Tat ca files da duoc luu vao: {OUTPUT_DIR.absolute()}")
    print("="*60)


if __name__ == '__main__':
    main()
