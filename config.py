"""
Configuration file cho Hybrid Recommender System
"""
import torch

# Device
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# Model settings
CF_EMBEDDING_DIM = 50
LLM_MODEL_NAME = 'all-MiniLM-L6-v2'  # Lightweight sentence-transformer
EXPLANATION_MODEL = 'gpt2'  # Lightweight generation model

# Training settings
EPOCHS = 20
LEARNING_RATE = 0.01
BATCH_SIZE = 256
DROPOUT = 0.1

# Data settings
MIN_RATINGS_PER_USER = 10
MIN_RATINGS_PER_ITEM = 5
TEST_RATIO = 0.2

# Recommendation settings
DEFAULT_TOP_K = 10
CF_WEIGHT = 0.7  # Weight cho CF score trong hybrid
SEMANTIC_WEIGHT = 0.3  # Weight cho semantic score trong hybrid

# Paths
DATA_DIR = './data'
MOVIES_DIR = './data/movielens'
BOOKS_FILE = './data/amazon_books.json'
OUTPUT_DIR = './models/checkpoints'

# Evaluation
EVALUATION_KS = [5, 10, 20]

# Semantic bridge
USE_SEMANTIC_BRIDGE = True
USE_RAG = True
MAX_CONTEXT_LENGTH = 512

# Cold-start
USE_POPULARITY_FALLBACK = True
POPULARITY_THRESHOLD = 100

