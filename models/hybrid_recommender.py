"""
Hybrid Recommender System kết hợp Matrix Factorization với LLM
Xử lý cả Books và Movies datasets
"""
import torch
import torch.nn as nn
import numpy as np
from typing import List, Tuple, Dict, Optional
from models.matrix_factorization import MatrixFactorization
from models.llm_semantic_bridge import LLMSemanticBridge
from rag.explanation_generator import ExplanationGenerator, SimpleExplanationGenerator


class HybridRecommender:
    """
    Hybrid recommender kết hợp CF và LLM-based semantic analysis
    """
    
    def __init__(
        self,
        n_users: int,
        n_items: int,
        cf_embedding_dim: int = 50,
        use_llm: bool = True,
        use_rag: bool = True,
        device: str = 'cpu'
    ):
        """
        Args:
            n_users: Số lượng users
            n_items: Số lượng items
            cf_embedding_dim: Chiều embedding cho CF
            use_llm: Sử dụng LLM hay không
            use_rag: Sử dụng RAG hay không
            device: 'cpu' hoặc 'cuda'
        """
        self.device = device
        self.n_users = n_users
        self.n_items = n_items
        self.use_llm = use_llm
        self.use_rag = use_rag
        
        # Matrix Factorization model
        self.cf_model = MatrixFactorization(
            n_users=n_users,
            n_items=n_items,
            embedding_dim=cf_embedding_dim
        ).to(device)
        
        # LLM semantic bridge
        if use_llm:
            self.semantic_bridge = LLMSemanticBridge(device=device)
            # Precomputed embeddings có thể được load sau
        
        # Explanation generator
        if use_rag:
            self.explanation_gen = ExplanationGenerator(device=device)
        else:
            self.explanation_gen = SimpleExplanationGenerator()
        
        # Storage
        self.user_item_history: Dict[int, set] = {}
        self.item_metadata: Dict[int, Dict] = {}
    
    def add_user_item_interaction(self, user_id: int, item_id: int, rating: float = 1.0):
        """Thêm interaction cho training"""
        if user_id not in self.user_item_history:
            self.user_item_history[user_id] = set()
        self.user_item_history[user_id].add(item_id)
    
    def add_item_metadata(
        self,
        item_id: int,
        description: str,
        item_type: str = 'movie',
        reviews: Optional[List[str]] = None
    ):
        """Thêm metadata cho một item"""
        self.item_metadata[item_id] = {
            'description': description,
            'type': item_type,
            'reviews': reviews or []
        }
        
        # Add to semantic bridge
        if self.use_llm:
            if item_type == 'movie':
                self.semantic_bridge.process_movie_metadata(item_id, description, reviews)
            else:
                self.semantic_bridge.process_book_metadata(item_id, description, reviews)
        
        # Add to explanation generator
        context = description
        if reviews:
            context += " " + " ".join(reviews[:2])
        self.explanation_gen.add_item_context(item_id, context, item_type)
    
    def train_cf(self, train_data: List[Tuple[int, int, float]], epochs: int = 10, lr: float = 0.01):
        """
        Train collaborative filtering model
        
        Args:
            train_data: List [(user_id, item_id, rating), ...]
            epochs: Số epochs
            lr: Learning rate
            
        Returns:
            List losses qua các epochs
        """
        self.cf_model.train()
        optimizer = torch.optim.Adam(self.cf_model.parameters(), lr=lr)
        criterion = nn.MSELoss()
        losses = []
        
        for epoch in range(epochs):
            total_loss = 0
            
            for user_id, item_id, rating in train_data:
                optimizer.zero_grad()
                
                user_tensor = torch.tensor([user_id], device=self.device)
                item_tensor = torch.tensor([item_id], device=self.device)
                
                prediction = self.cf_model(user_tensor, item_tensor)
                
                target = torch.tensor([rating], device=self.device)
                loss = criterion(prediction, target)
                
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
            
            avg_loss = total_loss / len(train_data)
            losses.append(avg_loss)
            if epoch % 5 == 0:
                print(f"Epoch {epoch}, Loss: {avg_loss:.4f}")
        
        return losses
    
    def recommend(
        self,
        user_id: int,
        top_k: int = 10,
        use_semantic: bool = True,
        item_filter: Optional[List[int]] = None,
        item_type: Optional[str] = None
    ) -> List[Tuple[int, float]]:
        """
        Generate recommendations cho một user
        
        Args:
            user_id: ID của user
            top_k: Số lượng recommendations
            use_semantic: Sử dụng semantic bridge hay không
            item_filter: Filter items (optional)
            item_type: 'book' hoặc 'movie' (optional)
            
        Returns:
            List [(item_id, score), ...]
        """
        self.cf_model.eval()
        
        with torch.no_grad():
            # Get CF predictions
            if item_filter:
                item_array = np.array(item_filter)
                cf_scores = []
                for item_id in item_filter:
                    user_tensor = torch.tensor([user_id], device=self.device)
                    item_tensor = torch.tensor([item_id], device=self.device)
                    score = self.cf_model(user_tensor, item_tensor).item()
                    cf_scores.append(score)
                cf_scores = np.array(cf_scores)
                
                # Sort và lấy top-k
                top_indices = np.argsort(cf_scores)[-top_k:][::-1]
                top_items = item_array[top_indices]
                top_scores = cf_scores[top_indices]
            else:
                # Predict tất cả items
                top_items = self.cf_model.predict(user_id, top_k=top_k)
                top_scores = np.ones(top_k)  # Placeholder scores
            
            recommendations = [(int(item_id), float(score)) for item_id, score in zip(top_items, top_scores)]
        
        # Nếu sử dụng semantic bridge, adjust scores
        if use_semantic and self.use_llm:
            enhanced_recommendations = []
            
            for item_id, cf_score in recommendations:
                # Get semantic score
                item_meta = self.item_metadata.get(item_id, {})
                item_t = item_meta.get('type', 'movie')
                
                # Tìm semantic similar items
                similar_items = self.semantic_bridge.find_semantic_similar_items(
                    item_id, item_t, top_k=5
                )
                
                # Average similarity score
                if similar_items:
                    semantic_score = np.mean([sim for _, sim in similar_items])
                else:
                    semantic_score = 0.5
                
                # Combine scores (weighted average)
                combined_score = 0.7 * cf_score + 0.3 * semantic_score
                
                enhanced_recommendations.append((item_id, combined_score))
            
            # Re-sort by combined score
            recommendations = sorted(enhanced_recommendations, key=lambda x: x[1], reverse=True)[:top_k]
        
        return recommendations
    
    def explain(self, user_id: int, item_id: int, score: float) -> str:
        """
        Generate explanation cho một recommendation
        
        Args:
            user_id: User ID
            item_id: Item ID
            score: Recommendation score
            
        Returns:
            Explanation string
        """
        item_meta = self.item_metadata.get(item_id, {})
        item_type = item_meta.get('type', 'movie')
        
        explanation = self.explanation_gen.generate_explanation(
            user_id, item_id, score, item_type
        )
        
        return explanation
    
    def explain_hybrid(
        self,
        user_id: int,
        item_id: int,
        cf_score: float,
        semantic_score: float
    ) -> str:
        """Generate hybrid explanation"""
        item_meta = self.item_metadata.get(item_id, {})
        item_type = item_meta.get('type', 'movie')
        
        explanation = self.explanation_gen.explain_hybrid_recommendation(
            user_id, item_id, cf_score, semantic_score, item_type
        )
        
        return explanation
    
    def recommend_with_explanations(
        self,
        user_id: int,
        top_k: int = 10,
        item_filter: Optional[List[int]] = None
    ) -> List[Dict]:
        """
        Generate recommendations kèm explanations
        
        Returns:
            List [{'item_id': ..., 'score': ..., 'explanation': ...}, ...]
        """
        recommendations = self.recommend(user_id, top_k, item_filter=item_filter)
        
        results = []
        for item_id, score in recommendations:
            explanation = self.explain(user_id, item_id, score)
            
            results.append({
                'item_id': item_id,
                'score': score,
                'explanation': explanation
            })
        
        return results
    
    def save(self, path: str):
        """Save model"""
        torch.save({
            'cf_model': self.cf_model.state_dict(),
            'user_item_history': self.user_item_history,
            'item_metadata': self.item_metadata,
            'n_users': self.n_users,
            'n_items': self.n_items
        }, path)
    
    def load(self, path: str):
        """Load model"""
        checkpoint = torch.load(path, map_location=self.device)
        self.cf_model.load_state_dict(checkpoint['cf_model'])
        self.user_item_history = checkpoint['user_item_history']
        self.item_metadata = checkpoint['item_metadata']


class ColdStartRecommender(HybridRecommender):
    """
    Recommender tối ưu cho cold-start problem
    Sử dụng metadata và semantic similarity khi không có interaction data
    """
    
    def recommend_for_new_user(
        self,
        initial_items: List[int],
        top_k: int = 10
    ) -> List[Tuple[int, float]]:
        """
        Recommend cho new user dựa trên initial preferences
        
        Args:
            initial_items: List initial items mà user thích
            top_k: Số lượng recommendations
            
        Returns:
            List [(item_id, score), ...]
        """
        if self.use_llm:
            # Tìm items tương tự về mặt semantic
            all_similar_items = []
            
            for item_id in initial_items:
                item_meta = self.item_metadata.get(item_id, {})
                item_t = item_meta.get('type', 'movie')
                
                similar = self.semantic_bridge.find_semantic_similar_items(item_id, item_t, top_k=20)
                
                for sim_item_id, sim_score in similar:
                    if sim_item_id not in initial_items:
                        all_similar_items.append((sim_item_id, sim_score))
            
            # Aggregate scores
            item_scores = {}
            for item_id, score in all_similar_items:
                if item_id not in item_scores:
                    item_scores[item_id] = []
                item_scores[item_id].append(score)
            
            # Average scores
            avg_scores = [(item_id, np.mean(scores)) for item_id, scores in item_scores.items()]
            
            # Sort và lấy top-k
            avg_scores.sort(key=lambda x: x[1], reverse=True)
            
            return avg_scores[:top_k]
        else:
            # Fallback: return popular items
            return self.recommend(0, top_k)  # Dummy user

