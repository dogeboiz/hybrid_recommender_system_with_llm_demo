"""
Training script cho Hybrid Recommender System
"""
import torch
import argparse
import numpy as np
from pathlib import Path
import sys

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from models.hybrid_recommender import HybridRecommender
from data_processing.movie_data import MovieLensDataProcessor
from data_processing.book_data import AmazonBooksDataProcessor
from utils.evaluation import RecommenderEvaluator, print_metrics


def train_movies(data_dir: str, output_dir: str, epochs: int = 20, lr: float = 0.01):
    """Train model trên MovieLens dataset"""
    
    print("="*60)
    print("TRAINING HYBRID RECOMMENDER ON MOVIELENS")
    print("="*60)
    
    # Load data
    processor = MovieLensDataProcessor(data_dir)
    processor.load_data()
    processor.preprocess(min_ratings_per_user=10, min_ratings_per_item=5)
    
    # Split train/test
    train_df, test_df = processor.get_train_test_split(test_ratio=0.2)
    
    # Training data
    train_data = []
    for _, row in train_df.iterrows():
        train_data.append((int(row['userId']), int(row['movieId']), float(row['rating'])))
    
    test_data = []
    for _, row in test_df.iterrows():
        test_data.append((int(row['userId']), int(row['movieId']), float(row['rating'])))
    
    print(f"\nTrain samples: {len(train_data)}")
    print(f"Test samples: {len(test_data)}")
    
    # Initialize recommender
    recommender = HybridRecommender(
        n_users=processor.n_users,
        n_items=processor.n_items,
        cf_embedding_dim=50,
        use_llm=True,
        use_rag=True,
        device='cuda' if torch.cuda.is_available() else 'cpu'
    )
    
    # Add metadata
    print("\nAdding movie metadata...")
    for i in range(min(1000, len(processor.movies_df))):  # Sample 1000 movies
        movie_info = processor.movies_df.iloc[i]
        movie_id = int(movie_info['movieId'])
        
        if movie_id in processor.item_id_map:
            mapped_id = processor.item_id_map[movie_id]
            title = movie_info.get('title', 'Unknown')
            genres = movie_info.get('genres', 'Unknown')
            
            description = f"{title}. Genres: {genres}"
            
            recommender.add_item_metadata(
                mapped_id,
                description,
                item_type='movie'
            )
    
    # Train CF model
    print("\nTraining Collaborative Filtering model...")
    losses = recommender.train_cf(train_data, epochs=epochs, lr=lr)
    
    # Evaluate
    print("\nEvaluating model...")
    evaluator = RecommenderEvaluator(test_data)
    metrics = evaluator.evaluate(recommender, ks=[5, 10, 20])
    
    print_metrics(metrics)
    
    # Save model
    output_path = Path(output_dir) / 'hybrid_movies_model.pt'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    recommender.save(str(output_path))
    print(f"\nModel saved to: {output_path}")
    
    return recommender, metrics, losses


def train_books(data_file: str, output_dir: str, epochs: int = 20, lr: float = 0.01):
    """Train model trên Amazon Books dataset"""
    
    print("="*60)
    print("TRAINING HYBRID RECOMMENDER ON AMAZON BOOKS")
    print("="*60)
    
    # Load data
    processor = AmazonBooksDataProcessor(data_file)
    processor.load_data(format='json')
    processor.preprocess(min_ratings_per_user=10, min_ratings_per_item=10)
    
    # Split train/test
    train_df, test_df = processor.get_train_test_split(test_ratio=0.2)
    
    # Training data
    train_data = []
    for _, row in train_df.iterrows():
        train_data.append((int(row['userId']), int(row['itemId']), float(row['rating'])))
    
    test_data = []
    for _, row in test_df.iterrows():
        test_data.append((int(row['userId']), int(row['itemId']), float(row['rating'])))
    
    print(f"\nTrain samples: {len(train_data)}")
    print(f"Test samples: {len(test_data)}")
    
    # Initialize recommender
    recommender = HybridRecommender(
        n_users=processor.n_users,
        n_items=processor.n_items,
        cf_embedding_dim=50,
        use_llm=True,
        use_rag=True,
        device='cuda' if torch.cuda.is_available() else 'cpu'
    )
    
    # Add metadata (sample)
    print("\nAdding book metadata...")
    sample_df = train_df.sample(min(1000, len(train_df)))
    
    for _, row in sample_df.iterrows():
        item_id = int(row['itemId'])
        review_text = str(row.get('reviewText', ''))
        summary = str(row.get('summary', ''))
        
        if review_text:
            description = f"{summary}. Review: {review_text[:200]}"
            recommender.add_item_metadata(
                item_id,
                description,
                item_type='book'
            )
    
    # Train CF model
    print("\nTraining Collaborative Filtering model...")
    losses = recommender.train_cf(train_data, epochs=epochs, lr=lr)
    
    # Evaluate
    print("\nEvaluating model...")
    evaluator = RecommenderEvaluator(test_data)
    metrics = evaluator.evaluate(recommender, ks=[5, 10, 20])
    
    print_metrics(metrics)
    
    # Save model
    output_path = Path(output_dir) / 'hybrid_books_model.pt'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    recommender.save(str(output_path))
    print(f"\nModel saved to: {output_path}")
    
    return recommender, metrics, losses


def main():
    parser = argparse.ArgumentParser(description='Train Hybrid Recommender System')
    parser.add_argument('--dataset', type=str, choices=['movies', 'books', 'both'], 
                       default='movies', help='Dataset to use')
    parser.add_argument('--data_dir', type=str, default='./data/movielens',
                       help='Path to MovieLens data directory')
    parser.add_argument('--books_file', type=str, default='./data/amazon_books.json',
                       help='Path to Amazon Books data file')
    parser.add_argument('--output_dir', type=str, default='./models/checkpoints',
                       help='Output directory for models')
    parser.add_argument('--epochs', type=int, default=20,
                       help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=0.01,
                       help='Learning rate')
    
    args = parser.parse_args()
    
    if args.dataset in ['movies', 'both']:
        try:
            train_movies(args.data_dir, args.output_dir, args.epochs, args.lr)
        except Exception as e:
            print(f"Error training on movies: {e}")
    
    if args.dataset in ['books', 'both']:
        try:
            train_books(args.books_file, args.output_dir, args.epochs, args.lr)
        except Exception as e:
            print(f"Error training on books: {e}")


if __name__ == '__main__':
    main()

