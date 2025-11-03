# Tóm tắt dự án: Hybrid Recommender System với LLM

## 📋 Mục tiêu đã hoàn thành

### 1. Kiến trúc Hệ thống

✅ **Collaborative Filtering (CF)**
- Matrix Factorization với user/item embeddings
- LightGCN cho graph-based recommendations
- Support sparse và dense interactions

✅ **LLM Semantic Bridge**
- Sử dụng Sentence Transformers để encode metadata
- Tạo semantic embeddings từ descriptions và reviews
- Tính similarity cross-domain (sách-phim)

✅ **RAG Pipeline**
- Retrieval-Augmented Generation cho explanations
- Context-aware recommendations
- Template-based và LLM-generated explanations

✅ **Cold-start Handling**
- Recommend dựa trên initial preferences
- Metadata-based similarity
- Popularity fallback mechanism

## 🏗️ Cấu trúc Code

### Models (`models/`)
- `matrix_factorization.py`: MF và LightGCN implementations
- `llm_semantic_bridge.py`: LLM semantic bridge component
- `hybrid_recommender.py`: Main hybrid recommender system

### Data Processing (`data_processing/`)
- `movie_data.py`: MovieLens dataset processor
- `book_data.py`: Amazon Books dataset processor

### RAG (`rag/`)
- `explanation_generator.py`: RAG pipeline cho explanations

### Training (`train/`)
- `train_hybrid.py`: Training script với CLI arguments

### Utilities (`utils/`)
- `metrics.py`: Precision, Recall, NDCG, F1, etc.
- `evaluation.py`: Evaluator class với comprehensive metrics

## 🔬 Tính năng nổi bật

### 1. Hybrid Approach
```python
# CF score (0.7) + Semantic score (0.3)
combined_score = 0.7 * cf_score + 0.3 * semantic_score
```

### 2. Cross-domain Similarity
```python
similarity = bridge.cross_domain_similarity(book_id, movie_id)
# Tìm movies tương tự một cuốn sách
```

### 3. Explanation Generation
```python
# RAG-based explanations
explanation = recommender.explain(user_id, item_id, score)
# "I recommend this movie because it matches your interests..."
```

### 4. Cold-start Support
```python
# Dựa trên initial preferences
recommendations = cold_start_rec.recommend_for_new_user(
    initial_items=[0, 5, 10],
    top_k=10
)
```

## 📊 Datasets Support

### MovieLens
- User ratings
- Movie metadata (title, genres)
- Tags và reviews

### Amazon Books
- Book reviews và ratings
- Summaries
- Full review text

## 🎓 Usage Examples

### Basic Usage
```python
from models.hybrid_recommender import HybridRecommender

recommender = HybridRecommender(
    n_users=1000, n_items=500,
    use_llm=True, use_rag=True
)

recommendations = recommender.recommend(user_id=0, top_k=10)
```

### With Explanations
```python
results = recommender.recommend_with_explanations(
    user_id=0, top_k=5
)
# Returns: [{'item_id': ..., 'score': ..., 'explanation': ...}, ...]
```

### Cold-start
```python
from models.hybrid_recommender import ColdStartRecommender

cold_rec = ColdStartRecommender(...)
recommendations = cold_rec.recommend_for_new_user(
    initial_items=[0, 5, 10], top_k=5
)
```

## 📈 Evaluation Metrics

Hệ thống hỗ trợ đầy đủ metrics:
- Precision@K
- Recall@K  
- F1@K
- NDCG@K
- Hit Rate@K
- MSE/MAE/RMSE (rating prediction)

## 🚀 Deployment Ready

✅ **Configurable**: `config.py`
✅ **Training Script**: `train/train_hybrid.py`
✅ **Examples**: `examples/example_usage.py`
✅ **Documentation**: README, GETTING_STARTED, this file
✅ **Demo**: Jupyter notebook `demo.ipynb`

## 🔄 Workflow

```
1. Load Data → 2. Preprocess → 3. Train CF → 4. Add Metadata → 
5. Initialize LLM Bridge → 6. Train Model → 7. Evaluate → 8. Save
```

## 💡 Key Innovations

1. **Semantic Bridge** giữa books và movies
2. **RAG-based explanations** thay vì template cứng
3. **Hybrid scoring** kết hợp CF và semantic signals
4. **Cold-start optimization** với metadata

## 📦 Dependencies

- PyTorch >= 2.0
- Transformers >= 4.30
- Sentence Transformers >= 2.2
- scikit-learn, pandas, numpy

## 🎯 Kết quả mong đợi

- **Tăng độ chính xác**: Semantic understanding bổ sung cho CF
- **Giải quyết cold-start**: Metadata-based recommendations
- **Giải thích tốt hơn**: RAG pipeline cho natural explanations
- **Cross-domain**: Bridge giữa sách và phim

## 🔮 Hướng phát triển

1. **Multi-task learning**: Train CF và LLM cùng lúc
2. **Advanced attention**: Attention mechanisms cho hybrid
3. **Graph models**: LightGCN enhancement
4. **Personalization**: User embedding + metadata fusion
5. **A/B testing**: So sánh với baselines

## 📝 Notes

- Code structure modular và dễ mở rộng
- Support cả CPU và GPU
- Configurable hyperparameters
- Comprehensive evaluation suite

