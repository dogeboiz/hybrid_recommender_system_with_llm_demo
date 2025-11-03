"""
Script để chạy model và tạo các sơ đồ, mô hình
Xuất ra folder output/
"""
from train.train_hybrid import train_movies, train_books
from utils.evaluation import RecommenderEvaluator, print_metrics
from data_processing.book_data import AmazonBooksDataProcessor
from data_processing.movie_data import MovieLensDataProcessor
from models.matrix_factorization import MatrixFactorization
from models.hybrid_recommender import HybridRecommender
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import argparse
import sys
from typing import List, Dict, Tuple, Optional
import json

# Add parent directory to path
sys.path.append(str(Path(__file__).parent))


# Cấu hình matplotlib
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10
sns.set_style("whitegrid")

# Tạo folder output
OUTPUT_DIR = Path('output')
OUTPUT_DIR.mkdir(exist_ok=True)


def create_model_architecture_diagram(recommender, output_path: Path):
    """Tạo sơ đồ kiến trúc model"""
    fig, ax = plt.subplots(figsize=(14, 10))
    ax.axis('off')

    # Tạo sơ đồ kiến trúc
    components = [
        "Hybrid Recommender System",
        "Collaborative Filtering\n(Matrix Factorization)",
        "LLM Semantic Bridge",
        "RAG Pipeline",
        "User Embeddings",
        "Item Embeddings",
        "Metadata Processing",
        "Explanation Generator"
    ]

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

    ax.set_title("Kiến trúc Hybrid Recommender System",
                 fontsize=16, weight='bold', pad=20)

    plt.tight_layout()
    plt.savefig(output_path / 'model_architecture.png',
                dpi=300, bbox_inches='tight')
    plt.close()
    print(
        f"[+] Da tao so do kien truc: {output_path / 'model_architecture.png'}")


def plot_training_curves(losses: List[float], output_path: Path, dataset_name: str = ""):
    """Vẽ biểu đồ training loss"""
    fig, ax = plt.subplots(figsize=(10, 6))

    epochs = range(1, len(losses) + 1)
    ax.plot(epochs, losses, 'b-', linewidth=2, label='Training Loss')
    ax.scatter(epochs, losses, c='blue', s=30, zorder=5)

    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_title(
        f'Training Loss Curve {dataset_name}', fontsize=14, weight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path / 'training_curves.png',
                dpi=300, bbox_inches='tight')
    plt.close()
    print(
        f"[+] Da tao bieu do training: {output_path / 'training_curves.png'}")


def plot_evaluation_metrics(metrics: Dict[str, float], output_path: Path):
    """Vẽ biểu đồ evaluation metrics"""
    # Tách metrics theo loại
    ranking_metrics = {}
    other_metrics = {}

    for key, value in metrics.items():
        if '@' in key:
            ranking_metrics[key] = value
        else:
            other_metrics[key] = value

    # Vẽ ranking metrics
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


def visualize_model_structure(model, output_path: Path):
    """Visualize cấu trúc model"""
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.axis('off')

    # Lấy thông tin model
    if hasattr(model, 'cf_model'):
        cf_model = model.cf_model
        n_users = model.n_users
        n_items = model.n_items

        # Thông tin model
        info_text = f"""
        Hybrid Recommender Model Structure
        
        Model Components:
        • Collaborative Filtering (Matrix Factorization)
          - User Embeddings: {n_users} users × embedding_dim
          - Item Embeddings: {n_items} items × embedding_dim
          - User Bias: {n_users} × 1
          - Item Bias: {n_items} × 1
        
        • LLM Semantic Bridge: {'Enabled' if model.use_llm else 'Disabled'}
        • RAG Pipeline: {'Enabled' if model.use_rag else 'Disabled'}
        
        Total Parameters:
        """

        # Đếm parameters
        total_params = sum(p.numel() for p in cf_model.parameters())
        trainable_params = sum(p.numel()
                               for p in cf_model.parameters() if p.requires_grad)

        info_text += f"""
        - Total: {total_params:,}
        - Trainable: {trainable_params:,}
        
        Embedding Dimensions:
        - CF Embedding Dim: {cf_model.embedding_dim}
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


def create_embedding_visualization(model, output_path: Path, n_samples: int = 100):
    """Visualize embeddings bằng PCA"""
    try:
        from sklearn.decomposition import PCA

        if hasattr(model, 'cf_model'):
            cf_model = model.cf_model
            cf_model.eval()

            # Lấy item embeddings
            with torch.no_grad():
                item_embeddings = cf_model.item_embedding.weight.cpu().numpy()
                user_embeddings = cf_model.user_embedding.weight.cpu().numpy()

            # Sample nếu quá nhiều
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


def run_demo_mode(output_path: Path, dataset_name: str = 'movies'):
    """Chạy ở chế độ demo khi không có dataset"""
    print("\n" + "="*60)
    print("CHE DO DEMO - TAO VISUALIZATIONS TU DU LIEU GIA LAP")
    print("="*60)

    # Tạo model giả lập
    n_users = 1000
    n_items = 500
    recommender = HybridRecommender(
        n_users=n_users,
        n_items=n_items,
        cf_embedding_dim=50,
        use_llm=False,  # Tắt LLM để tránh lỗi khi không có dataset
        use_rag=False,
        device='cpu'
    )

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

    # Losses giả lập
    epochs = 20
    losses = [0.5 * np.exp(-i/5) + 0.1 + np.random.normal(0, 0.02)
              for i in range(epochs)]

    # Tạo tất cả visualizations
    print("\n" + "="*60)
    print("TAO CAC SO DO VA MO HINH")
    print("="*60)

    create_model_architecture_diagram(recommender, output_path)
    visualize_model_structure(recommender, output_path)
    plot_training_curves(losses, output_path, f"({dataset_name} - Demo)")
    plot_evaluation_metrics(metrics, output_path)
    create_embedding_visualization(recommender, output_path)
    save_model_info(recommender, metrics, output_path)

    print("\n" + "="*60)
    print("[+] HOAN TAT!")
    print(f"[*] Tat ca files da duoc luu vao: {output_path.absolute()}")
    print("[*] NOTE: Day la ket qua DEMO. De co ket qua that,")
    print("[*] vui long download dataset va chay lai script.")
    print("="*60)


def save_model_info(recommender, metrics: Dict, output_path: Path):
    """Lưu thông tin model vào file JSON"""
    model_info = {
        'n_users': recommender.n_users,
        'n_items': recommender.n_items,
        'use_llm': recommender.use_llm,
        'use_rag': recommender.use_rag,
        'device': recommender.device,
    }

    if hasattr(recommender, 'cf_model'):
        model_info['cf_embedding_dim'] = recommender.cf_model.embedding_dim
        total_params = sum(p.numel()
                           for p in recommender.cf_model.parameters())
        model_info['total_parameters'] = total_params

    model_info['metrics'] = metrics

    with open(output_path / 'model_info.json', 'w', encoding='utf-8') as f:
        json.dump(model_info, f, indent=2, ensure_ascii=False)

    print(f"[+] Da luu thong tin model: {output_path / 'model_info.json'}")


def run_model_and_generate_visualizations(
    dataset: str = 'movies',
    data_dir: str = './data/movielens',
    books_file: str = './data/amazon_books.json',
    epochs: int = 20,
    lr: float = 0.01,
    train_new: bool = True
):
    """Chạy model và tạo tất cả visualizations"""

    print("="*60)
    print("CHAY MODEL VA TAO SO DO/MO HINH")
    print("="*60)

    losses = []
    metrics = {}
    recommender = None

    # Training hoặc load model
    if train_new:
        print(f"\n>> Training model tren dataset: {dataset}")

        if dataset == 'movies':
            try:
                recommender, metrics, losses = train_movies(
                    data_dir, str(OUTPUT_DIR), epochs, lr)
            except Exception as e:
                print(f"[!] Loi khi train movies: {e}")
                print("[*] Dataset khong tim thay. Chuyen sang che do DEMO...")
                print("[*] Tao visualizations tu du lieu gia lap...")
                return run_demo_mode(OUTPUT_DIR, dataset_name=dataset)

        elif dataset == 'books':
            try:
                recommender, metrics, losses = train_books(
                    books_file, str(OUTPUT_DIR), epochs, lr)
            except Exception as e:
                print(f"[!] Loi khi train books: {e}")
                print("[*] Dataset khong tim thay. Chuyen sang che do DEMO...")
                print("[*] Tao visualizations tu du lieu gia lap...")
                return run_demo_mode(OUTPUT_DIR, dataset_name=dataset)

    else:
        # Load model da train
        model_path = OUTPUT_DIR / f'hybrid_{dataset}_model.pt'
        if not model_path.exists():
            print(f"[!] Khong tim thay model: {model_path}")
            print("   Dang train model moi...")
            return run_model_and_generate_visualizations(
                dataset, data_dir, books_file, epochs, lr, train_new=True
            )

        print(f"\n[*] Dang load model tu: {model_path}")
        # Cần load model (sẽ cần data để khởi tạo)
        print("[!] Chuc nang load model can duoc implement")
        return

    if recommender is None:
        print("[!] Khong the tao recommender")
        return

    print("\n" + "="*60)
    print("TAO CAC SO DO VA MO HINH")
    print("="*60)

    # Tạo tất cả visualizations
    create_model_architecture_diagram(recommender, OUTPUT_DIR)
    visualize_model_structure(recommender, OUTPUT_DIR)

    if losses:
        plot_training_curves(losses, OUTPUT_DIR, f"({dataset})")

    if metrics:
        plot_evaluation_metrics(metrics, OUTPUT_DIR)

    create_embedding_visualization(recommender, OUTPUT_DIR)
    save_model_info(recommender, metrics, OUTPUT_DIR)

    print("\n" + "="*60)
    print("[+] HOAN TAT!")
    print(f"[*] Tat ca files da duoc luu vao: {OUTPUT_DIR.absolute()}")
    print("="*60)


def main():
    parser = argparse.ArgumentParser(
        description='Chạy model và tạo sơ đồ/mô hình')
    parser.add_argument('--dataset', type=str, choices=['movies', 'books'],
                        default='movies', help='Dataset để sử dụng')
    parser.add_argument('--data_dir', type=str, default='./data/movielens',
                        help='Đường dẫn đến MovieLens data')
    parser.add_argument('--books_file', type=str, default='./data/amazon_books.json',
                        help='Đường dẫn đến Amazon Books file')
    parser.add_argument('--output_dir', type=str, default='./output',
                        help='Thư mục output')
    parser.add_argument('--epochs', type=int, default=20,
                        help='Số epochs training')
    parser.add_argument('--lr', type=float, default=0.01,
                        help='Learning rate')
    parser.add_argument('--load_model', action='store_true',
                        help='Load model da train thay vi train moi')

    args = parser.parse_args()

    # Cập nhật OUTPUT_DIR
    global OUTPUT_DIR
    OUTPUT_DIR = Path(args.output_dir)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    run_model_and_generate_visualizations(
        dataset=args.dataset,
        data_dir=args.data_dir,
        books_file=args.books_file,
        epochs=args.epochs,
        lr=args.lr,
        train_new=not args.load_model
    )


if __name__ == '__main__':
    main()
