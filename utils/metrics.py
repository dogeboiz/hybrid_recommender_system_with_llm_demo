"""
Evaluation metrics cho recommender systems
"""
import numpy as np
from typing import List, Tuple, Set, Dict, Optional
from sklearn.metrics import mean_squared_error, mean_absolute_error


def precision_at_k(y_true: List[int], y_pred: List[int], k: int) -> float:
    """
    Precision@K
    
    Args:
        y_true: True item IDs
        y_pred: Predicted item IDs (sorted by score)
        k: Top-k items
        
    Returns:
        Precision score
    """
    y_pred_k = y_pred[:k]
    
    if len(y_pred_k) == 0:
        return 0.0
    
    n_hits = len(set(y_true) & set(y_pred_k))
    precision = n_hits / k
    
    return precision


def recall_at_k(y_true: List[int], y_pred: List[int], k: int) -> float:
    """
    Recall@K
    
    Args:
        y_true: True item IDs
        y_pred: Predicted item IDs
        k: Top-k items
        
    Returns:
        Recall score
    """
    y_pred_k = y_pred[:k]
    
    if len(y_true) == 0:
        return 0.0
    
    n_hits = len(set(y_true) & set(y_pred_k))
    recall = n_hits / len(y_true)
    
    return recall


def f1_at_k(y_true: List[int], y_pred: List[int], k: int) -> float:
    """F1 score at K"""
    prec = precision_at_k(y_true, y_pred, k)
    rec = recall_at_k(y_true, y_pred, k)
    
    if prec + rec == 0:
        return 0.0
    
    f1 = 2 * (prec * rec) / (prec + rec)
    return f1


def hit_rate_at_k(y_true: List[int], y_pred: List[int], k: int) -> float:
    """Hit rate at K - whether there's at least one hit"""
    y_pred_k = y_pred[:k]
    hits = len(set(y_true) & set(y_pred_k))
    
    return 1.0 if hits > 0 else 0.0


def ndcg_at_k(y_true: List[int], y_pred: List[int], k: int) -> float:
    """
    Normalized Discounted Cumulative Gain at K
    
    Args:
        y_true: True item IDs
        y_pred: Predicted item IDs (sorted)
        k: Top-k items
        
    Returns:
        NDCG score
    """
    y_pred_k = y_pred[:k]
    
    # Calculate DCG
    dcg = 0.0
    for i, item_id in enumerate(y_pred_k):
        if item_id in y_true:
            rel = 1.0
            dcg += rel / np.log2(i + 2)  # i+2 because log2(1) = 0
    
    # Calculate IDCG
    idcg = 0.0
    relevant_items = set(y_true) & set(y_pred_k)
    for i, _ in enumerate(sorted(relevant_items, reverse=True)):
        if i >= k:
            break
        idcg += 1.0 / np.log2(i + 2)
    
    if idcg == 0:
        return 0.0
    
    ndcg = dcg / idcg
    return ndcg


def mse(y_true: List[float], y_pred: List[float]) -> float:
    """Mean Squared Error"""
    return mean_squared_error(y_true, y_pred)


def mae(y_true: List[float], y_pred: List[float]) -> float:
    """Mean Absolute Error"""
    return mean_absolute_error(y_true, y_pred)


def rmse(y_true: List[float], y_pred: List[float]) -> float:
    """Root Mean Squared Error"""
    return np.sqrt(mse(y_true, y_pred))


def calculate_metrics(
    y_true: List[int],
    y_pred: List[int],
    y_true_ratings: Optional[List[float]] = None,
    y_pred_ratings: Optional[List[float]] = None,
    ks: List[int] = [5, 10, 20]
) -> Dict[str, float]:
    """
    Calculate tất cả metrics
    
    Args:
        y_true: True item IDs
        y_pred: Predicted item IDs
        y_true_ratings: True ratings (optional)
        y_pred_ratings: Predicted ratings (optional)
        ks: List K values
        
    Returns:
        Dict với tất cả metrics
    """
    metrics = {}
    
    # Ranking metrics
    for k in ks:
        metrics[f'precision@{k}'] = precision_at_k(y_true, y_pred, k)
        metrics[f'recall@{k}'] = recall_at_k(y_true, y_pred, k)
        metrics[f'f1@{k}'] = f1_at_k(y_true, y_pred, k)
        metrics[f'hit_rate@{k}'] = hit_rate_at_k(y_true, y_pred, k)
        metrics[f'ndcg@{k}'] = ndcg_at_k(y_true, y_pred, k)
    
    # Rating prediction metrics
    if y_true_ratings and y_pred_ratings:
        metrics['mse'] = mse(y_true_ratings, y_pred_ratings)
        metrics['mae'] = mae(y_true_ratings, y_pred_ratings)
        metrics['rmse'] = rmse(y_true_ratings, y_pred_ratings)
    
    return metrics

