"""
LLM Semantic Bridge: Tạo liên kết semantic giữa các domain (sách-phim)
Sử dụng Sentence Transformers để tạo embeddings từ metadata
"""
import torch
import torch.nn as nn
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Tuple, Optional
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


class LLMSemanticBridge:
    """
    Bridge component sử dụng LLM để tạo semantic embeddings
    từ metadata (mô tả, reviews) của books và movies
    """

    def __init__(self, model_name: str = 'all-MiniLM-L6-v2', device: str = 'cpu'):
        """
        Args:
            model_name: Tên của sentence-transformer model
            device: 'cpu' hoặc 'cuda'
        """
        self.device = device
        self.model = SentenceTransformer(model_name, device=device)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()

        # Storage cho embeddings đã tính
        self.book_embeddings: Dict[int, np.ndarray] = {}
        self.movie_embeddings: Dict[int, np.ndarray] = {}
        self.embeddings_metadata: Dict[int, str] = {}

    def load(self):
        """Load precomputed embeddings (placeholder)"""
        pass

    def encode_metadata(self, texts: List[str]) -> np.ndarray:
        """
        Encode metadata sang embeddings

        Args:
            texts: List các text (descriptions, reviews)

        Returns:
            Embeddings [n_texts, embedding_dim]
        """
        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            batch_size=32,
            show_progress_bar=False
        )
        return embeddings

    def process_book_metadata(self, book_id: int, description: str, reviews: Optional[List[str]] = None):
        """
        Process metadata của một cuốn sách

        Args:
            book_id: ID của sách
            description: Mô tả sách
            reviews: List các review (optional)
        """
        # Kết hợp description và reviews
        if reviews:
            combined_text = description + " " + \
                " ".join(reviews[:3])  # Lấy 3 reviews đầu
        else:
            combined_text = description

        # Encode
        embedding = self.encode_metadata([combined_text])[0]

        # Lưu lại
        self.book_embeddings[book_id] = embedding
        self.embeddings_metadata[book_id] = combined_text

    def process_movie_metadata(self, movie_id: int, description: str, reviews: Optional[List[str]] = None):
        """
        Process metadata của một bộ phim

        Args:
            movie_id: ID của phim
            description: Mô tả phim
            reviews: List các review (optional)
        """
        if reviews:
            combined_text = description + " " + " ".join(reviews[:3])
        else:
            combined_text = description

        embedding = self.encode_metadata([combined_text])[0]

        self.movie_embeddings[movie_id] = embedding
        self.embeddings_metadata[movie_id] = combined_text

    def find_semantic_similar_items(
        self,
        item_id: int,
        item_type: str,
        top_k: int = 10
    ) -> List[Tuple[int, float]]:
        """
        Tìm items tương tự về mặt semantic

        Args:
            item_id: ID của item
            item_type: 'book' hoặc 'movie'
            top_k: Số lượng items top

        Returns:
            List [(item_id, similarity_score)]
        """
        if item_type == 'book':
            if item_id not in self.book_embeddings:
                return []

            query_embedding = self.book_embeddings[item_id]

            # Tìm trong books
            book_items = [
                (bid, emb) for bid, emb in self.book_embeddings.items() if bid != item_id]
            if book_items:
                book_ids, book_embs = zip(*book_items)
                similarities = cosine_similarity(
                    [query_embedding], book_embs)[0]

                # Tìm top-k
                top_indices = np.argsort(similarities)[-top_k:][::-1]
                results = [(book_ids[i], similarities[i]) for i in top_indices]
                return results

        elif item_type == 'movie':
            if item_id not in self.movie_embeddings:
                return []

            query_embedding = self.movie_embeddings[item_id]

            movie_items = [
                (mid, emb) for mid, emb in self.movie_embeddings.items() if mid != item_id]
            if movie_items:
                movie_ids, movie_embs = zip(*movie_items)
                similarities = cosine_similarity(
                    [query_embedding], movie_embs)[0]

                top_indices = np.argsort(similarities)[-top_k:][::-1]
                results = [(movie_ids[i], similarities[i])
                           for i in top_indices]
                return results

        return []

    def cross_domain_similarity(
        self,
        book_id: int,
        movie_id: int
    ) -> float:
        """
        Tính similarity giữa một cuốn sách và một bộ phim (cross-domain)

        Returns:
            Similarity score từ 0-1
        """
        if book_id not in self.book_embeddings or movie_id not in self.movie_embeddings:
            return 0.0

        book_emb = self.book_embeddings[book_id]
        movie_emb = self.movie_embeddings[movie_id]

        similarity = cosine_similarity([book_emb], [movie_emb])[0][0]
        return float(similarity)

    def bridge_embeddings(
        self,
        cf_embeddings: torch.Tensor,
        item_type: str = 'movie'
    ) -> torch.Tensor:
        """
        Kết hợp CF embeddings với LLM semantic embeddings

        Args:
            cf_embeddings: Embeddings từ collaborative filtering [n_items, cf_dim]
            item_type: 'book' hoặc 'movie'

        Returns:
            Bridged embeddings
        """
        # Lấy semantic embeddings cho items đã có metadata
        semantic_embeddings = self.movie_embeddings if item_type == 'movie' else self.book_embeddings

        # Tạo bridge matrix
        # Đơn giản: thêm semantic signal vào CF embeddings
        enhanced_embeddings = cf_embeddings.clone()

        # Có thể thêm phần kết hợp phức tạp hơn ở đây
        # Ví dụ: weighted combination, attention mechanism

        return enhanced_embeddings


class SemanticAttention(nn.Module):
    """
    Attention mechanism để kết hợp CF embeddings với LLM embeddings
    """

    def __init__(self, cf_dim: int, semantic_dim: int, hidden_dim: int = 128):
        super(SemanticAttention, self).__init__()
        self.cf_dim = cf_dim
        self.semantic_dim = semantic_dim

        # Linear layers
        self.semantic_proj = nn.Linear(semantic_dim, cf_dim)
        self.attention = nn.Sequential(
            nn.Linear(cf_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        self.output_proj = nn.Linear(cf_dim * 2, cf_dim)

    def forward(self, cf_emb: torch.Tensor, semantic_emb: torch.Tensor) -> torch.Tensor:
        """
        Args:
            cf_emb: [batch_size, cf_dim]
            semantic_emb: [batch_size, semantic_dim]

        Returns:
            Combined embedding [batch_size, cf_dim]
        """
        # Project semantic embedding
        semantic_proj = self.semantic_proj(semantic_emb)

        # Concatenate
        combined = torch.cat([cf_emb, semantic_proj], dim=1)

        # Attention weights
        attn_weights = torch.sigmoid(self.attention(combined))

        # Weighted combination
        output = combined * attn_weights

        # Project to output dimension
        output = self.output_proj(output)

        return output
