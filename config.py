# config.py
import os

# Infrastructure
DB_URL = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/zustand_rag")

# Model for encoding the Dense Embeddings, thus, for performing Search too.
ENCODING_MODEL_NAME = "BAAI/bge-small-en-v1.5"

# Model for reranking. It analyzes pairs [CLS] query [SEP] response [SEP], generating more rich analyses (I think).
# "BAAI/bge-reranker-base" is lightweight and fast
# "BAAI/bge-reranker-large" offers maximum precision
RERANKER_MODEL_NAME = "BAAI/bge-reranker-base"

# ================================
# LangGraph graph constants
# ================================
CONFIDENCE_THRESHOLD = 0.70 # Less than this, it re-queries.
MAX_RETRIES = 1             # Save on LLM calls.
TOP_N_CHUNKS = 4            # How many chunks to return from the Reranking process
TOP_K_HYBRID_SEARCH_RESULTS = 25    # How many results to take in Hybrid Retrieval
COMMON_PINGS = {"ping", "pong", "test", "hello", "hi", "hey", "hola", "thanks", "thank you"} # Easy non-relevance detection.