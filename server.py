import os
import time
import uuid
import json

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from net_patch import force_ipv4
force_ipv4()

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import List, Dict, Any
from fastapi.middleware.cors import CORSMiddleware

from graph import rag_app
from search import pool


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
    pool.close()
    print("Shutting down RAG Server...")

app = FastAPI(title="Zustand RAG Service (API)", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origin=["*"],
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

class QueryResponse(BaseModel):
    answer: str
    citations: List[CitationItem]



@app.post("/api/chat", response_model=QueryResponse)
def chat_endpoint(request: QueryRequest):
    req_id = str(uuid.uuid4())[:6]
    t0 = time.perf_counter()
    print(f"[{req_id}] START | query='{request.query[:30]}...'")
    if not request.query.strip():
        raise HTTPException(
            status_code=400,
            detail="Query cannot be empty."
        )

    result = rag_app.invoke({
        "query": request.query
    })

    print(f"[{req_id}] DONE | duration={time.perf_counter() - t0:.2f}s")
    return result["final_response"]

@app.post("/api/chat/stream")
async def chat_stream_endpoint(request: QueryRequest):
    if not request.query.strip():
        raise HTTPException(
            status_code=400,
            detail="Query cannot be empty."
        )

    async def event_generator():
        # Stream events from LangGraph execution
        async for event in rag_app.astream_events({"query": request.query}, version="v2"):
            kind = event["event"]

            # When rerank_node completes, send the retrieved citations to the client
            # IMMEDIATELY
            if kind == "on_chain_end" and event["name"] == "rerank_node":
                output = event["data"].get("output", {})
                citations = output.get("reranked_docs", [])

                citation_payload = [
                    {
                        "citation_index": i + 1,
                        "source_file": doc.metadata.get("source_file", ""),
                        "header": doc.metadata.get("header", ""),
                        "preview": doc.page_content[:200]
                    }
                    for i, doc in enumerate(citations)
                ]
                yield f"event: citations\ndata: {json.dumps(citation_payload)}\n\n"

            # When the LLM streams tokens inside generate_node
            elif kind == "on_chat_model_stream":
                chunk = event["data"]["chunk"]
                if chunk.content:
                    yield f"event: token\ndata: {json.dumps({'token': chunk.content})}\n\n"

            yield "event: done\ndata: {}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)