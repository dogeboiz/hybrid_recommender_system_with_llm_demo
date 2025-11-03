# Hệ thống Khuyến nghị Sách và Phim với LLM

## 🎯 Tổng quan
Hệ thống khuyến nghị hybrid kết hợp **Collaborative Filtering** (Matrix Factorization/LightGCN) với **Large Language Models** (LLMs) để:
- ✅ Tăng độ chính xác gợi ý thông qua semantic understanding
- ✅ Xử lý **cold-start problem** bằng metadata
- ✅ Sinh giải thích tự nhiên cho các gợi ý với RAG pipeline
- ✅ Bridge ngữ nghĩa giữa domain sách và phim

## 🛠 Công nghệ
- **PyTorch**: Framework deep learning
- **Hugging Face Transformers**: LLM models  
- **Sentence Transformers**: Semantic embeddings
- **Amazon Books Dataset**: Dữ liệu sách
- **MovieLens Dataset**: Dữ liệu phim

## 📁 Cấu trúc dự án
```
llm_movies_book/
├── data/                    # Datasets (download và đặt vào đây)
│   ├── movielens/          # MovieLens dataset
│   └── amazon_books.json   # Amazon Books dataset
├── models/                  # Model implementations
│   ├── matrix_factorization.py    # MF và LightGCN
│   ├── llm_semantic_bridge.py     # LLM semantic bridge
│   └── hybrid_recommender.py      # Hybrid system
├── data_processing/         # Data loading và preprocessing
│   ├── movie_data.py
│   └── book_data.py
├── rag/                     # RAG pipeline
│   └── explanation_generator.py
├── train/                   # Training scripts
│   └── train_hybrid.py
├── utils/                   # Utilities
│   ├── metrics.py           # Evaluation metrics
│   └── evaluation.py        # Evaluator
├── examples/                 # Usage examples
│   └── example_usage.py
├── notebooks/               # Jupyter notebooks
└── config.py                # Configuration

```

## ✨ Tính năng chính

### 1. Collaborative Filtering
- Matrix Factorization cho user-item interactions
- LightGCN với graph convolutions
- Support cả sparse và dense interactions

### 2. LLM Semantic Bridge
- Sử dụng Sentence Transformers để tạo embeddings từ metadata
- Tạo liên kết semantic giữa các domain (sách-phim)
- Cross-domain similarity calculation

### 3. RAG Pipeline
- Retrieval-Augmented Generation cho explanations
- Context-aware recommendation explanations
- Natural language generation

### 4. Cold-start Handling
- Recommend dựa trên initial preferences
- Metadata-based similarity
- Popularity fallback

## 🚀 Cài đặt

```bash
# Clone repository
git clone <repo-url>
cd llm_movies_book

# Install dependencies
pip install -r requirements.txt
```

## 📊 Chuẩn bị Data

### MovieLens Dataset
```bash
# Download từ https://grouplens.org/datasets/movielens/
# Extract vào ./data/movielens/
# Cần files: ratings.csv, movies.csv
```

### Amazon Books Dataset
```bash
# Download từ https://cseweb.ucsd.edu/~jmcauley/datasets.html#amazon_reviews
# Đặt file JSON vào ./data/amazon_books.json
```

## 🎓 Chạy Training

```bash
# Train trên MovieLens
python train/train_hybrid.py --dataset movies

# Train trên Amazon Books
python train/train_hybrid.py --dataset books

# Train trên cả hai
python train/train_hybrid.py --dataset both
```

## 💡 Sử dụng

### Basic Usage
```python
from models.hybrid_recommender import HybridRecommender

# Khởi tạo model
recommender = HybridRecommender(
    n_users=1000,
    n_items=500,
    cf_embedding_dim=50,
    use_llm=True,
    use_rag=True
)

# Lấy gợi ý cho user
recommendations = recommender.recommend(user_id=0, top_k=10)

# Lấy giải thích
explanation = recommender.explain(user_id=0, item_id=5, score=4.5)
print(explanation)
```

### With Explanations
```python
# Get recommendations with explanations
results = recommender.recommend_with_explanations(
    user_id=0,
    top_k=5
)

for item in results:
    print(f"Item {item['item_id']}: {item['score']:.2f}")
    print(f"Explanation: {item['explanation']}")
```

### Cold-start
```python
from models.hybrid_recommender import ColdStartRecommender

# New user với initial preferences
initial_items = [0, 5, 10]  # Items user đã thích

cold_start_rec = ColdStartRecommender(...)
recommendations = cold_start_rec.recommend_for_new_user(
    initial_items=initial_items,
    top_k=10
)
```

## 📈 Evaluation Metrics

Hệ thống hỗ trợ các metrics:
- **Precision@K**: Precision at top-K
- **Recall@K**: Recall at top-K  
- **F1@K**: F1 score at top-K
- **NDCG@K**: Normalized Discounted Cumulative Gain
- **Hit Rate@K**: Hit rate at top-K
- **MSE/MAE/RMSE**: Rating prediction error

## 🎓 Notebook Demo

Xem `demo.ipynb` để biết cách sử dụng chi tiết.

## 📝 Cấu hình

Chỉnh sửa `config.py` để thay đổi:
- Model hyperparameters
- Training settings
- Device selection
- Evaluation metrics

## 🔬 Thử nghiệm

Xem file `examples/example_usage.py` để biết các ví dụ sử dụng.

## 📜 License

MIT License

## 👥 Contributors

- Your Name

## 🙏 Acknowledgments

- MovieLens dataset team
- Amazon reviews dataset  
- Hugging Face team

