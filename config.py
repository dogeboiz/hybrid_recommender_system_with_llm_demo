"""
Configuration for Hybrid Recommender System (GPU-optimized defaults for RTX 4070).
"""
import os
import torch

# Device / performance (i7-14700HX + RTX 4070 Laptop ~8GB VRAM)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_WORKERS = min(8, os.cpu_count() or 4)
PIN_MEMORY = torch.cuda.is_available()
CUDNN_BENCHMARK = True
USE_AMP = torch.cuda.is_available()

# Model
CF_EMBEDDING_DIM = 64
LIGHTGCN_LAYERS = 3
SEMANTIC_DIM = 384  # all-MiniLM-L6-v2
LLM_ENCODER_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EXPLANATION_MODEL = "gpt2"
USE_SEMANTIC_FUSION = True

# RAG / explanations
USE_RAG = True
USE_RAG_GENERATOR = True  # GPT-2 grounded generation (FAISS retrieve → generate)
RAG_TOP_K = 5
FAISS_USE_GPU = False
MAX_CONTEXT_LENGTH = 512
RAG_MAX_NEW_TOKENS = 80

# Training (BPR, batched) — tuned for defense-quality warm+cold
EPOCHS = 80
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 4096
NEG_PER_POS = 4
EARLY_STOP_PATIENCE = 12
SEED = 42

# Data
DATA_DIR = "./data"
MOVIES_DIR = "./data/movielens"
BOOKS_FILE = "./data/amazon_books.jsonl"
MIN_RATINGS_PER_USER = 10
MIN_RATINGS_PER_ITEM = 5
POSITIVE_RATING_THRESHOLD = 3.5
TEST_RATIO = 0.2
COLD_START_ITEM_RATIO = 0.10
LEAVE_ONE_OUT = True

# Recommendation / eval
DEFAULT_TOP_K = 10
EVALUATION_KS = [5, 10]
# He et al. 2017: rank positive vs 100 random negatives (warm/all).
# Cold-start: rank only within cold candidates.
EVAL_NEG_SAMPLES = 100

# SASRec sequential baseline (Kang & McAuley, ICDM 2018)
SASREC_MAX_LEN = 50
SASREC_HIDDEN = 64
SASREC_LAYERS = 2
SASREC_HEADS = 2

# BERT4Rec sequential baseline (Sun et al., CIKM 2019)
BERT4REC_MAX_LEN = 50
BERT4REC_HIDDEN = 64
BERT4REC_LAYERS = 2
BERT4REC_HEADS = 2
BERT4REC_MASK_PROB = 0.2
OUTPUT_DIR = "./output"
CHECKPOINT_DIR = "./models/checkpoints"
RESULTS_DIR = "./output/results"
