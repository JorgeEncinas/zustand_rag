import os
import time
import uuid

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from utils.net_patch import force_ipv4
force_ipv4()

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
from fastapi.middleware.cors import CORSMiddleware

from orchestration.graph import rag_app
from retrieval.search import pool


@asynccontextmanager
async def lifespan(app: FastAPI):
    # --- STARTUP PHASE --- 
    # Runs ONCE before Uvicorn starts accepting incoming HTTP traffic.
    print("=" * 60)
    print("Starting Zustand RAG API Server...")
    print("Pre-loading models & graph pipeline...")
    t0 = time.perf_counter()
    # Warm-up call (optional, loads weights and caches into memory)
    try:
        # 1. Warm up DB connection pool
        with pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1;")
        
        # 2. Touch local models (embedder / reranker) if imported
        # model.encode("warmup", normalize_embeddings=True)

        elapsed = time.perf_counter() - t0
        print(f"Pipeline ready! Warm-up completed in {elapsed:.2f}s")
    except Exception as e:
        print(f"Warm-up failed: {e}")
    print("=" * 60)
    yield # Handover point: The server stays here while running requests.

    # --- SHUTDOWN PHASE ---
    # Runs ONCE when you hit Ctrl+C or kill the process.
    pool.close()
    print("Shutting down RAG Server...")

app = FastAPI(title="Zustand RAG Service (API)", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

class QueryRequest(BaseModel):
    query: str

class CitationItem(BaseModel):
    citation_index: int
    source_file: str
    header: str | None
    preview: str

class EvaluationMetadata(BaseModel):
    score: float
    retries: int

class QueryResponse(BaseModel):
    answer: str
    citations: List[CitationItem]
    evaluation: EvaluationMetadata | None = None


@app.post("/api/chat", response_model=QueryResponse)
def chat_endpoint(request: QueryRequest):
    if not request.query.strip():
        raise HTTPException(
            status_code=400,
            detail="Query cannot be empty."
        )
    
    req_id = str(uuid.uuid4())[:6]
    t0 = time.perf_counter()
    print(f"[{req_id}] START | query='{request.query[:30]}...'")
    
    initial_state = {
        "original_query": request.query,
        "current_dense_query": request.query,
        "current_sparse_query": request.query,
        "retry_count": 0,
        "relevance_score": 0.0,
        "unanswered_aspects": [],
        "raw_candidates": [],
        "reranked_chunks": [],
        "final_response": {}
    }

    final_state = rag_app.invoke(initial_state)

    print(
        f"[{req_id}] DONE | duration={time.perf_counter() - t0:.2f}s\n"
        f"Final Score: {final_state.get('relevance_score', 0.0):.2f}\n"
        f"Retries Taken: {final_state.get('retry_count', 0)}"
    )
    return final_state["final_response"]


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)