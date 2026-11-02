import os
import time

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from net_patch import force_ipv4
force_ipv4()

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any

from graph import rag_app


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
        rag_app.invoke({"query": "ping"})
        elapsed = time.perf_counter() - t0
        print(f"Pipeline ready! Warm-up completed in {elapsed:.2f}s")
    except Exception as e:
        print(f"Warm-up failed: {e}")
    print("=" * 60)
    yield # Handover point: The server stays here while running requests.

    # --- SHUTDOWN PHASE ---
    # Runs ONCE when you hit Ctrl+C or kill the process.
    print("Shutting down RAG Server...")

app = FastAPI(title="Zustand RAG Service (API)", lifespan=lifespan)

class QueryRequest(BaseModel):
    query: str

class CitationItem(BaseModel):
    citation_index: int
    source_file: str
    header: str | None
    preview: str

class QueryResponse(BaseModel):
    answer: str
    citations: List[CitationItem]

@app.post("/api/chat", response_model=QueryResponse)
def chat_endpoint(request: QueryRequest):
    if not request.query.strip():
        raise HTTPException(
            status_code=400,
            detail="Query cannot be empty."
        )

    result = rag_app.invoke({
        "query": request.query
    })
    return result["final_response"]

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)