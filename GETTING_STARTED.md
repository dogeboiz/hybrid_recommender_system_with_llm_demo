# Hướng dẫn bắt đầu

## 1. Cài đặt môi trường

```bash
# Tạo virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# hoặc
venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

## 2. Download Datasets

### MovieLens Dataset
1. Truy cập: https://grouplens.org/datasets/movielens/
2. Download "Latest small dataset"
3. Extract vào `./data/movielens/`
4. Cần có files:
   - `ratings.csv`
   - `movies.csv`

### Amazon Books Dataset
1. Truy cập: https://cseweb.ucsd.edu/~jmcauley/datasets.html#amazon_reviews
2. Download "Books" category (hoặc subset nhỏ hơn)
3. Đặt file vào `./data/amazon_books.json`

## 3. Chạy Quick Start

### Option 1: Train model mới

```bash
python train/train_hybrid.py --dataset movies --epochs 20
```

### Option 2: Sử dụng example

```bash
python examples/example_usage.py
```

### Option 3: Jupyter Notebook

```bash
jupyter notebook demo.ipynb
```

## 4. Cấu trúc Training

### Training Flow
```
1. Load data (MovieLens hoặc Amazon Books)
2. Preprocess: filter, normalize, map IDs
3. Split train/test (80/20)
4. Initialize HybridRecommender
5. Add metadata cho items
6. Train CF model (Matrix Factorization)
7. Evaluate metrics
8. Save model checkpoint
```

### Các thành phần chính

#### A. Collaborative Filtering
- Matrix Factorization model
- User và Item embeddings
- Bias terms cho cold-start

#### B. LLM Semantic Bridge  
- Sentence Transformers để encode metadata
- Tạo semantic embeddings cho books/movies
- Tính similarity cross-domain

#### C. RAG Pipeline
- Retrieve context từ metadata
- Generate explanations bằng LLM
- Template-based explanations

## 5. Tùy chỉnh Model

### Thay đổi hyperparameters

Chỉnh sửa `config.py`:
```python
CF_EMBEDDING_DIM = 50  # Embedding dimension
EPOCHS = 20            # Số epochs
LEARNING_RATE = 0.01   # Learning rate
```

### Tắt LLM (chỉ dùng CF)

```python
recommender = HybridRecommender(
    n_users=1000,
    n_items=500,
    use_llm=False,  # Tắt LLM
    use_rag=False
)
```

### Sử dụng LightGCN thay vì MF

Chỉnh sửa `models/hybrid_recommender.py` để sử dụng `LightGCN` class.

## 6. Evaluation

### Chạy evaluation
```python
from utils.evaluation import RecommenderEvaluator

# Evaluate
evaluator = RecommenderEvaluator(test_data)
metrics = evaluator.evaluate(recommender, ks=[5, 10, 20])

# Print kết quả
from utils.evaluation import print_metrics
print_metrics(metrics)
```

### Metrics output
```
EVALUATION RESULTS
==================================================
Ranking Metrics:
  precision@5         : 0.1250
  precision@10        : 0.1000
  recall@5            : 0.0500
  recall@10           : 0.0800
  ndcg@5              : 0.1250
  ndcg@10             : 0.1500
  hit_rate@5          : 0.6000
  hit_rate@10         : 0.8000
==================================================
```

## 7. Troubleshooting

### Lỗi: CUDA out of memory
```python
# Giảm batch size hoặc embedding dimension
device = 'cpu'  # Hoặc không dùng GPU
```

### Lỗi: Dataset không tìm thấy
Kiểm tra đường dẫn dataset trong `train/train_hybrid.py` hoặc `config.py`

### Lỗi: LLM model download slow
Models tự động download từ Hugging Face lần đầu. Nếu chậm, pre-download:
```python
from transformers import AutoTokenizer, AutoModel
AutoModel.from_pretrained('gpt2')  # Pre-download
```

## 8. Tips

### Performance
- Sử dụng GPU nếu có: `device='cuda'`
- Giảm `CF_EMBEDDING_DIM` nếu memory thấp
- Filter data sớm để giảm size

### Accuracy
- Tăng `MIN_RATINGS_PER_USER` và `MIN_RATINGS_PER_ITEM`
- Thêm nhiều metadata cho items
- Tăng epochs và điều chỉnh learning rate

### Cold-start
- Thêm nhiều metadata cho items
- Sử dụng `ColdStartRecommender` subclass
- Enable semantic bridge

## 9. Next Steps

1. Experiment với hyperparameters
2. Thử thêm datasets khác
3. Customize RAG pipeline
4. Implement advanced features:
   - Multi-task learning
   - Attention mechanisms  
   - Graph-based models
   - Hybrid models khác

## 10. Resources

- PyTorch docs: https://pytorch.org/docs/
- Hugging Face: https://huggingface.co/
- Sentence Transformers: https://www.sbert.net/
- Recommender Systems course: https://www.coursera.org/learn/recommender-systems

