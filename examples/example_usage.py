"""
Example sử dụng Hybrid Recommender System
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import torch
import numpy as np
from models.hybrid_recommender import HybridRecommender
from data_processing.movie_data import MovieLensDataProcessor


def example_movie_recommendation():
    """Example: Recommend movies với explanations"""
    
    print("="*60)
    print("EXAMPLE: MOVIE RECOMMENDATION WITH EXPLANATIONS")
    print("="*60)
    
    # Load data
    processor = MovieLensDataProcessor('./data/movielens')
    processor.load_data()
    processor.preprocess()
    
    # Initialize recommender
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    recommender = HybridRecommender(
        n_users=processor.n_users,
        n_items=processor.n_items,
        cf_embedding_dim=50,
        use_llm=True,
        use_rag=True,
        device=device
    )
    
    # Train model (simplified - load from checkpoint nếu có)
    train_data = processor.get_all_training_data()[:10000]  # Sample
    recommender.train_cf(train_data, epochs=10, lr=0.01)
    
    # Add metadata cho một số movies
    for i in range(100):
        movie_info = processor.movies_df.iloc[i]
        movie_id = int(movie_info['movieId'])
        
        if movie_id in processor.item_id_map:
            mapped_id = processor.item_id_map[movie_id]
            title = movie_info.get('title', 'Unknown')
            genres = movie_info.get('genres', 'Unknown')
            
            description = f"{title}. Genres: {genres}"
            recommender.add_item_metadata(mapped_id, description, 'movie')
    
    # Recommend cho user 0
    user_id = 0
    print(f"\nGetting recommendations for user {user_id}...")
    
    recommendations = recommender.recommend(user_id, top_k=10)
    
    print(f"\nTop-10 Recommendations:")
    print("-" * 60)
    
    for rank, (item_id, score) in enumerate(recommendations, 1):
        # Get original movie ID
        original_id = processor.get_original_item_id(item_id)
        metadata = processor.get_movie_metadata(original_id)
        title = metadata.get('title', f'Item {item_id}')
        
        print(f"\n{rank}. {title}")
        print(f"   Score: {score:.4f}")
        
        # Get explanation
        explanation = recommender.explain(user_id, item_id, score)
        print(f"   Explanation: {explanation[:100]}...")


def example_cold_start():
    """Example: Handle cold-start problem"""
    
    print("\n" + "="*60)
    print("EXAMPLE: COLD-START RECOMMENDATION")
    print("="*60)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Giả sử user mới bắt đầu với một số preferences
    initial_movies = [0, 5, 10]  # User thích các movies này
    
    # Initialize cold-start recommender
    from models.hybrid_recommender import ColdStartRecommender
    
    recommender = ColdStartRecommender(
        n_users=1000,  # Dummy
        n_items=1000,
        cf_embedding_dim=50,
        use_llm=True,
        device=device
    )
    
    # Recommend dựa trên initial preferences
    recommendations = recommender.recommend_for_new_user(initial_movies, top_k=5)
    
    print("\nRecommendations for new user based on preferences:")
    for item_id, score in recommendations:
        print(f"  Item {item_id}: Score {score:.4f}")


def example_cross_domain():
    """Example: Cross-domain recommendation (Books <-> Movies)"""
    
    print("\n" + "="*60)
    print("EXAMPLE: CROSS-DOMAIN SEMANTIC BRIDGE")
    print("="*60)
    
    from models.llm_semantic_bridge import LLMSemanticBridge
    
    bridge = LLMSemanticBridge(device='cpu')
    
    # Process một số books và movies
    bridge.process_movie_metadata(
        0, 
        "A thrilling space adventure about exploration and discovery"
    )
    
    bridge.process_book_metadata(
        0,
        "A journey through space and time with epic adventures"
    )
    
    # Tính similarity
    similarity = bridge.cross_domain_similarity(0, 0)
    
    print(f"\nSemantic similarity between book 0 and movie 0: {similarity:.4f}")
    
    # Tìm books tương tự một movie
    similar_books = bridge.find_semantic_similar_items(0, 'book', top_k=3)
    print("\nBooks similar to movie 0:")
    for book_id, sim_score in similar_books:
        print(f"  Book {book_id}: {sim_score:.4f}")


if __name__ == '__main__':
    print("\n" + "="*60)
    print("HYBRID RECOMMENDER SYSTEM - EXAMPLES")
    print("="*60)
    
    try:
        # Example 1: Basic recommendations
        example_movie_recommendation()
        
        # Example 2: Cold-start
        example_cold_start()
        
        # Example 3: Cross-domain bridge
        example_cross_domain()
        
    except Exception as e:
        print(f"\nError running examples: {e}")
        import traceback
        traceback.print_exc()

