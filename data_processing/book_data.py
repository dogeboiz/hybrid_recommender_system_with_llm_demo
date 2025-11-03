"""
Data processing cho Amazon Books dataset
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import json


class AmazonBooksDataProcessor:
    """Processor cho Amazon Books dataset"""
    
    def __init__(self, data_file: str):
        """
        Args:
            data_file: Đường dẫn đến file data (JSON hoặc CSV)
        """
        self.data_file = data_file
        self.ratings_df: Optional[pd.DataFrame] = None
        self.books_df: Optional[pd.DataFrame] = None
        
        # Mappings
        self.user_id_map: Dict[int, int] = {}
        self.item_id_map: Dict[int, int] = {}
        self.reverse_user_map: Dict[int, int] = {}
        self.reverse_item_map: Dict[int, int] = {}
        
        self.n_users = 0
        self.n_items = 0
    
    def load_data(self, format: str = 'json'):
        """
        Load data
        
        Args:
            format: 'json' hoặc 'csv'
        """
        print(f"Loading Amazon Books data from {self.data_file}...")
        
        try:
            if format == 'json':
                # Load JSON file (Amazon reviews format)
                with open(self.data_file, 'r') as f:
                    data = json.load(f)
                
                # Convert to DataFrame
                records = []
                for item in data:
                    if 'reviewerID' in item and 'asin' in item and 'overall' in item:
                        records.append({
                            'userId': item['reviewerID'],
                            'itemId': item['asin'],
                            'rating': item['overall'],
                            'reviewText': item.get('reviewText', ''),
                            'summary': item.get('summary', '')
                        })
                
                self.ratings_df = pd.DataFrame(records)
                
            else:  # CSV
                self.ratings_df = pd.read_csv(self.data_file)
                
        except FileNotFoundError:
            print("Amazon Books dataset not found.")
            print("Download from: https://cseweb.ucsd.edu/~jmcauley/datasets.html#amazon_reviews")
            raise
    
    def preprocess(
        self,
        min_ratings_per_user: int = 10,
        min_ratings_per_item: int = 10,
        rating_threshold: float = 4.0
    ):
        """
        Preprocess data
        
        Args:
            min_ratings_per_user: Số ratings tối thiểu mỗi user
            min_ratings_per_item: Số ratings tối thiểu mỗi item
            rating_threshold: Threshold để coi là positive rating
        """
        print("Preprocessing Amazon Books data...")
        
        # Filter users
        if 'userId' in self.ratings_df.columns:
            user_counts = self.ratings_df.groupby('userId').size()
            valid_users = user_counts[user_counts >= min_ratings_per_user].index
            self.ratings_df = self.ratings_df[self.ratings_df['userId'].isin(valid_users)]
        
        # Filter items
        if 'itemId' in self.ratings_df.columns:
            item_counts = self.ratings_df.groupby('itemId').size()
            valid_items = item_counts[item_counts >= min_ratings_per_item].index
            self.ratings_df = self.ratings_df[self.ratings_df['itemId'].isin(valid_items)]
        
        # Create mappings
        unique_users = sorted(self.ratings_df['userId'].unique())
        unique_items = sorted(self.ratings_df['itemId'].unique())
        
        self.user_id_map = {orig_id: new_id for new_id, orig_id in enumerate(unique_users)}
        self.item_id_map = {orig_id: new_id for new_id, orig_id in enumerate(unique_items)}
        
        self.reverse_user_map = {v: k for k, v in self.user_id_map.items()}
        self.reverse_item_map = {v: k for k, v in self.item_id_map.items()}
        
        self.n_users = len(unique_users)
        self.n_items = len(unique_items)
        
        # Remap IDs
        self.ratings_df['userId'] = self.ratings_df['userId'].map(self.user_id_map)
        self.ratings_df['itemId'] = self.ratings_df['itemId'].map(self.item_id_map)
        
        print(f"After preprocessing: {self.n_users} users, {self.n_items} items")
    
    def get_train_test_split(self, test_ratio: float = 0.2, random_seed: int = 42):
        """
        Split data thành train và test
        
        Returns:
            (train_df, test_df)
        """
        np.random.seed(random_seed)
        
        test_mask = np.random.random(len(self.ratings_df)) < test_ratio
        
        train_df = self.ratings_df[~test_mask].copy()
        test_df = self.ratings_df[test_mask].copy()
        
        return train_df, test_df
    
    def get_interaction_matrix(self) -> np.ndarray:
        """Tạo interaction matrix"""
        matrix = np.zeros((self.n_users, self.n_items))
        
        for _, row in self.ratings_df.iterrows():
            user_idx = int(row['userId'])
            item_idx = int(row['itemId'])
            rating = row['rating']
            matrix[user_idx, item_idx] = rating
        
        return matrix
    
    def get_book_metadata(self, original_item_id: str) -> Dict:
        """
        Lấy metadata của một cuốn sách
        
        Args:
            original_item_id: Original item ID (ASIN)
            
        Returns:
            Dict với metadata
        """
        book_info = self.ratings_df[self.ratings_df['itemId'].map(self.reverse_item_map) == original_item_id]
        
        if len(book_info) == 0:
            return {}
        
        metadata = {
            'description': book_info.iloc[0].get('reviewText', ''),
            'summary': book_info.iloc[0].get('summary', '')
        }
        
        return metadata
    
    def get_all_training_data(self) -> List[Tuple[int, int, float]]:
        """Get training data dưới dạng list"""
        data = []
        
        for _, row in self.ratings_df.iterrows():
            user_id = int(row['userId'])
            item_id = int(row['itemId'])
            rating = float(row['rating'])
            
            data.append((user_id, item_id, rating))
        
        return data
    
    def get_book_reviews(self, original_item_id: str, top_n: int = 5) -> List[str]:
        """
        Lấy reviews của một cuốn sách
        
        Returns:
            List review texts
        """
        reviews = self.ratings_df[
            self.ratings_df['itemId'].map(self.reverse_item_map) == original_item_id
        ]['reviewText'].tolist()
        
        return reviews[:top_n] if len(reviews) > 0 else []

