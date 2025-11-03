"""
Evaluation utilities cho recommender systems
"""
import numpy as np
from typing import List, Dict, Tuple, Optional
from collections import defaultdict


class RecommenderEvaluator:
    """Evaluator cho recommender systems"""
    
    def __init__(self, test_data: List[Tuple[int, int, float]]):
        """
        Args:
            test_data: List [(user_id, item_id, rating), ...]
        """
        self.test_data = test_data
        
        # Build user-item ground truth
        self.user_items: Dict[int, set] = defaultdict(set)
        self.user_ratings: Dict[int, Dict[int, float]] = defaultdict(dict)
        
        for user_id, item_id, rating in test_data:
            self.user_items[user_id].add(item_id)
            self.user_ratings[user_id][item_id] = rating
    
    def evaluate(
        self,
        recommender,
        ks: List[int] = [5, 10, 20],
        n_users: Optional[int] = None
    ) -> Dict[str, float]:
        """
        Evaluate recommender system
        
        Args:
            recommender: Recommender object với method recommend()
            ks: List K values
            n_users: Số users để evaluate (None = tất cả)
            
        Returns:
            Dict metrics
        """
        all_metrics = defaultdict(list)
        
        user_ids = list(self.user_items.keys())
        
        if n_users is not None:
            user_ids = user_ids[:n_users]
        
        print(f"Evaluating on {len(user_ids)} users...")
        
        for user_id in user_ids:
            # Get ground truth
            true_items = list(self.user_items[user_id])
            
            # Get predictions
            try:
                recommendations = recommender.recommend(user_id, top_k=max(ks))
                pred_items = [item_id for item_id, _ in recommendations]
                pred_ratings = [score for _, score in recommendations]
                
                # Calculate metrics for each k
                for k in ks:
                    pred_k = pred_items[:k]
                    
                    # Precision, Recall, F1
                    if len(pred_k) > 0:
                        n_hits = len(set(true_items) & set(pred_k))
                        prec = n_hits / len(pred_k)
                        rec = n_hits / len(true_items) if len(true_items) > 0 else 0
                        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
                        hit = 1 if n_hits > 0 else 0
                        
                        all_metrics[f'precision@{k}'].append(prec)
                        all_metrics[f'recall@{k}'].append(rec)
                        all_metrics[f'f1@{k}'].append(f1)
                        all_metrics[f'hit_rate@{k}'].append(hit)
                        
                        # NDCG
                        ndcg = self._calculate_ndcg(true_items, pred_k)
                        all_metrics[f'ndcg@{k}'].append(ndcg)
                
            except Exception as e:
                print(f"Error evaluating user {user_id}: {e}")
                continue
        
        # Average metrics
        avg_metrics = {}
        for metric_name, values in all_metrics.items():
            if len(values) > 0:
                avg_metrics[metric_name] = np.mean(values)
        
        return avg_metrics
    
    def _calculate_ndcg(self, true_items: List[int], pred_items: List[int]) -> float:
        """Calculate NDCG"""
        dcg = 0.0
        true_set = set(true_items)
        
        for i, item_id in enumerate(pred_items):
            if item_id in true_set:
                rel = 1.0
                dcg += rel / np.log2(i + 2)
        
        # IDCG
        idcg = 0.0
        n_relevant = min(len(true_items), len(pred_items))
        for i in range(n_relevant):
            idcg += 1.0 / np.log2(i + 2)
        
        if idcg == 0:
            return 0.0
        
        return dcg / idcg
    
    def evaluate_rating_prediction(
        self,
        recommender,
        n_samples: int = 1000
    ) -> Dict[str, float]:
        """
        Evaluate rating prediction
        
        Args:
            recommender: Recommender object với method predict()
            n_samples: Số samples để evaluate
            
        Returns:
            Dict metrics
        """
        np.random.seed(42)
        sample_indices = np.random.choice(len(self.test_data), min(n_samples, len(self.test_data)), replace=False)
        
        true_ratings = []
        pred_ratings = []
        
        for idx in sample_indices:
            user_id, item_id, true_rating = self.test_data[idx]
            
            try:
                # Simple prediction from CF model
                import torch
                user_tensor = torch.tensor([user_id])
                item_tensor = torch.tensor([item_id])
                pred_rating = recommender.cf_model(user_tensor, item_tensor).item()
                
                true_ratings.append(true_rating)
                pred_ratings.append(pred_rating)
                
            except Exception as e:
                continue
        
        # Calculate metrics
        true_arr = np.array(true_ratings)
        pred_arr = np.array(pred_ratings)
        
        mse = np.mean((true_arr - pred_arr) ** 2)
        mae = np.mean(np.abs(true_arr - pred_arr))
        rmse = np.sqrt(mse)
        
        return {
            'mse': mse,
            'mae': mae,
            'rmse': rmse
        }


def print_metrics(metrics: Dict[str, float]):
    """Print metrics in a nice format"""
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    
    # Group by metric type
    ranking_metrics = {k: v for k, v in metrics.items() if '@' in k}
    rating_metrics = {k: v for k, v in metrics.items() if k in ['mse', 'mae', 'rmse']}
    
    if ranking_metrics:
        print("\nRanking Metrics:")
        for k, v in sorted(ranking_metrics.items()):
            print(f"  {k:20s}: {v:.4f}")
    
    if rating_metrics:
        print("\nRating Prediction Metrics:")
        for k, v in sorted(rating_metrics.items()):
            print(f"  {k:20s}: {v:.4f}")
    
    print("="*50 + "\n")

