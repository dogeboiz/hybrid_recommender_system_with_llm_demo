"""
Data processing cho MovieLens dataset
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional


class MovieLensDataProcessor:
    """Processor cho MovieLens dataset"""
    
    def __init__(self, data_dir: str):
        """
        Args:
            data_dir: Đường dẫn đến thư mục chứa data MovieLens
        """
        self.data_dir = data_dir
        self.ratings_df: Optional[pd.DataFrame] = None
        self.movies_df: Optional[pd.DataFrame] = None
        self.tags_df: Optional[pd.DataFrame] = None
        
        # Mappings
        self.user_id_map: Dict[int, int] = {}
        self.item_id_map: Dict[int, int] = {}
        self.reverse_user_map: Dict[int, int] = {}
        self.reverse_item_map: Dict[int, int] = {}
        
        self.n_users = 0
        self.n_items = 0
    
    def load_data(self):
        """Load tất cả data từ files"""
        try:
            # Load ratings
            self.ratings_df = pd.read_csv(
                f"{self.data_dir}/ratings.csv",
                dtype={'userId': int, 'movieId': int, 'rating': float}
            )
            
            # Load movies
            self.movies_df = pd.read_csv(
                f"{self.data_dir}/movies.csv",
                dtype={'movieId': int}
            )
            
            # Load tags nếu có
            try:
                self.tags_df = pd.read_csv(f"{self.data_dir}/tags.csv")
            except:
                self.tags_df = None
                
        except FileNotFoundError as e:
            print(f"Error loading data: {e}")
            print("Please download MovieLens dataset from https://grouplens.org/datasets/movielens/")
            raise
    
    def preprocess(self, min_ratings_per_user: int = 10, min_ratings_per_item: int = 5):
        """
        Preprocess data
        
        Args:
            min_ratings_per_user: Số lượng ratings tối thiểu mỗi user
            min_ratings_per_item: Số lượng ratings tối thiểu mỗi item
        """
        print("Preprocessing data...")
        
        # Filter users
        user_counts = self.ratings_df.groupby('userId').size()
        valid_users = user_counts[user_counts >= min_ratings_per_user].index
        self.ratings_df = self.ratings_df[self.ratings_df['userId'].isin(valid_users)]
        
        # Filter items
        item_counts = self.ratings_df.groupby('movieId').size()
        valid_items = item_counts[item_counts >= min_ratings_per_item].index
        self.ratings_df = self.ratings_df[self.ratings_df['movieId'].isin(valid_items)]
        
        # Create mappings
        unique_users = sorted(self.ratings_df['userId'].unique())
        unique_items = sorted(self.ratings_df['movieId'].unique())
        
        self.user_id_map = {orig_id: new_id for new_id, orig_id in enumerate(unique_users)}
        self.item_id_map = {orig_id: new_id for new_id, orig_id in enumerate(unique_items)}
        
        self.reverse_user_map = {v: k for k, v in self.user_id_map.items()}
        self.reverse_item_map = {v: k for k, v in self.item_id_map.items()}
        
        self.n_users = len(unique_users)
        self.n_items = len(unique_items)
        
        # Remap IDs
        self.ratings_df['userId'] = self.ratings_df['userId'].map(self.user_id_map)
        self.ratings_df['movieId'] = self.ratings_df['movieId'].map(self.item_id_map)
        
        print(f"After preprocessing: {self.n_users} users, {self.n_items} items")
    
    def get_train_test_split(self, test_ratio: float = 0.2, random_seed: int = 42):
        """
        Split data thành train và test
        
        Returns:
            (train_df, test_df)
        """
        np.random.seed(random_seed)
        
        # Stratified split
        test_mask = np.random.random(len(self.ratings_df)) < test_ratio
        
        train_df = self.ratings_df[~test_mask].copy()
        test_df = self.ratings_df[test_mask].copy()
        
        return train_df, test_df
    
    def get_interaction_matrix(self) -> np.ndarray:
        """
        Tạo interaction matrix
        
        Returns:
            Matrix [n_users, n_items]
        """
        matrix = np.zeros((self.n_users, self.n_items))
        
        for _, row in self.ratings_df.iterrows():
            user_idx = int(row['userId'])
            item_idx = int(row['movieId'])
            rating = row['rating']
            matrix[user_idx, item_idx] = rating
        
        return matrix
    
    def get_movie_metadata(self, original_movie_id: int) -> Dict:
        """
        Lấy metadata của một bộ phim
        
        Args:
            original_movie_id: Original movie ID
            
        Returns:
            Dict với metadata
        """
        if self.movies_df is None:
            return {}
        
        movie_info = self.movies_df[self.movies_df['movieId'] == original_movie_id]
        
        if len(movie_info) == 0:
            return {}
        
        movie_info = movie_info.iloc[0]
        
        metadata = {
            'title': movie_info.get('title', 'Unknown'),
            'genres': movie_info.get('genres', 'Unknown')
        }
        
        return metadata
    
    def get_all_training_data(self) -> List[Tuple[int, int, float]]:
        """
        Get training data dưới dạng list
        
        Returns:
            List [(user_id, item_id, rating), ...]
        """
        data = []
        
        for _, row in self.ratings_df.iterrows():
            user_id = int(row['userId'])
            item_id = int(row['movieId'])
            rating = float(row['rating'])
            
            data.append((user_id, item_id, rating))
        
        return data
    
    def get_original_item_id(self, mapped_id: int) -> int:
        """Convert mapped ID về original ID"""
        return self.reverse_item_map.get(mapped_id, mapped_id)

