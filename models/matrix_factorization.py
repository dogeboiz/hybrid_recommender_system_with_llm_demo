"""
Matrix Factorization Model cho Collaborative Filtering
Hỗ trợ cả Books và Movies datasets
"""
import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, Optional


class MatrixFactorization(nn.Module):
    """
    Matrix Factorization model sử dụng SVD cho user-item interactions.
    
    Args:
        n_users: Số lượng users
        n_items: Số lượng items
        embedding_dim: Chiều embedding vector (default: 50)
    """
    
    def __init__(self, n_users: int, n_items: int, embedding_dim: int = 50):
        super(MatrixFactorization, self).__init__()
        self.n_users = n_users
        self.n_items = n_items
        self.embedding_dim = embedding_dim
        
        # User và Item embeddings
        self.user_embedding = nn.Embedding(n_users, embedding_dim)
        self.item_embedding = nn.Embedding(n_items, embedding_dim)
        
        # Bias terms
        self.user_bias = nn.Embedding(n_users, 1)
        self.item_bias = nn.Embedding(n_items, 1)
        
        # Initialize weights
        self.user_embedding.weight.data.uniform_(0, 0.05)
        self.item_embedding.weight.data.uniform_(0, 0.05)
        self.user_bias.weight.data.uniform_(0, 0.05)
        self.item_bias.weight.data.uniform_(0, 0.05)
    
    def forward(self, user_ids: torch.Tensor, item_ids: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            user_ids: Tensor [batch_size] chứa user IDs
            item_ids: Tensor [batch_size] chứa item IDs
            
        Returns:
            Predicted ratings [batch_size]
        """
        # Lấy embeddings
        user_emb = self.user_embedding(user_ids)
        item_emb = self.item_embedding(item_ids)
        
        # Lấy bias
        user_b = self.user_bias(user_ids).squeeze()
        item_b = self.item_bias(item_ids).squeeze()
        
        # Tính dot product
        dot_product = (user_emb * item_emb).sum(dim=1)
        
        # Thêm bias
        prediction = dot_product + user_b + item_b
        
        return prediction
    
    def get_user_embedding(self, user_id: int) -> torch.Tensor:
        """Lấy embedding của một user"""
        return self.user_embedding(torch.tensor(user_id))
    
    def get_item_embedding(self, item_id: int) -> torch.Tensor:
        """Lấy embedding của một item"""
        return self.item_embedding(torch.tensor(item_id))
    
    def get_all_item_embeddings(self) -> torch.Tensor:
        """Lấy tất cả item embeddings"""
        return self.item_embedding.weight
    
    def predict(self, user_id: int, top_k: int = 10, item_ids: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Predict ratings cho một user
        
        Args:
            user_id: ID của user
            top_k: Số lượng gợi ý hàng đầu
            item_ids: Danh sách item IDs để predict (nếu None thì predict tất cả)
            
        Returns:
            Top-k item IDs đã được sắp xếp
        """
        self.eval()
        
        with torch.no_grad():
            user_emb = self.user_embedding(torch.tensor(user_id))
            user_bias = self.user_bias(torch.tensor(user_id)).squeeze()
            
            if item_ids is None:
                # Predict cho tất cả items
                all_item_emb = self.item_embedding.weight
                all_item_bias = self.item_bias.weight.squeeze()
                
                # Tính ratings: [n_items]
                ratings = (user_emb.unsqueeze(0) * all_item_emb).sum(dim=1) + user_bias + all_item_bias
                
                # Lấy top-k
                _, top_indices = torch.topk(ratings, top_k)
                
                return top_indices.cpu().numpy()
            else:
                # Predict cho subset items
                item_tensor = torch.tensor(item_ids)
                item_emb = self.item_embedding(item_tensor)
                item_bias = self.item_bias(item_tensor).squeeze()
                
                ratings = (user_emb.unsqueeze(0) * item_emb).sum(dim=1) + user_bias + item_bias
                _, top_indices = torch.topk(ratings, min(top_k, len(item_ids)))
                
                return item_ids[top_indices.cpu().numpy()]


class LightGCN(nn.Module):
    """
    LightGCN: Simplified Graph Convolution Network
    Áp dụng cho hybrid recommender với multiple domains
    """
    
    def __init__(self, n_users: int, n_items: int, embedding_dim: int = 64, n_layers: int = 3):
        super(LightGCN, self).__init__()
        self.n_users = n_users
        self.n_items = n_items
        self.embedding_dim = embedding_dim
        self.n_layers = n_layers
        
        # Base embeddings
        self.user_embedding = nn.Embedding(n_users, embedding_dim)
        self.item_embedding = nn.Embedding(n_items, embedding_dim)
        
        # Initialize
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)
    
    def forward(self, adj_matrix) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass qua LightGCN layers
        
        Args:
            adj_matrix: Adjacency matrix [n_users + n_items, n_users + n_items]
            
        Returns:
            Final user và item embeddings
        """
        all_embeddings = torch.cat([self.user_embedding.weight, self.item_embedding.weight])
        
        embeddings_list = [all_embeddings]
        
        # Propagation qua n_layers
        for _ in range(self.n_layers):
            if adj_matrix.is_sparse:
                all_embeddings = torch.sparse.mm(adj_matrix, all_embeddings)
            else:
                all_embeddings = torch.mm(adj_matrix, all_embeddings)
            embeddings_list.append(all_embeddings)
        
        # Average pooling
        embeddings = torch.stack(embeddings_list, dim=0).mean(dim=0)
        
        user_embeddings = embeddings[:self.n_users]
        item_embeddings = embeddings[self.n_users:]
        
        return user_embeddings, item_embeddings
    
    def predict(self, user_embeddings: torch.Tensor, item_embeddings: torch.Tensor) -> torch.Tensor:
        """Predict ratings bằng inner product"""
        return torch.matmul(user_embeddings, item_embeddings.T)

