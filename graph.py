import os
import time
import asyncio
from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()

from typing import List, Dict, Any, TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage

from search import hybrid_search
from rerank import rerank_chunks

api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

# 1. Define the Structured Envelope Schema
class RAGResponseEnvelope(BaseModel):
    answer: str = Field(
        description="The clear, grounded answer in Markdown formatting. Do not include raw source citations in the prose."
    )
    cited_indices: List[int] = Field(
        default_factory=list,
        description="The integer indices (e.g. [1, 2]) of the context blocks that directly support this answer."
    )

# 2. Attach structured output to the model
raw_llm = ChatGoogleGenerativeAI(
    model="gemini-3.6-flash",
    api_key=api_key,
    request_timeout=30.0,
    max_retries=2,
    transport="rest",
)
structured_llm = raw_llm.with_structured_output(RAGResponseEnvelope)

# 1. Define the shared state structure
class RAGState(TypedDict):
    query: str
    raw_candidates: List[Any]
    reranked_chunks: List[Dict[str, Any]]
    final_response: Dict[str, Any]

# 2. Node: Hybrid Retrieval
def retrieve_node(state: RAGState) -> Dict[str, Any]:
    t0 = time.perf_counter()
    query = state["query"]
    # Fetch candidate pool (e.g. top 15 candidates)
    candidates = hybrid_search(query, top_k=15, fetch_k=30)
    print(f"[TIMING] retrieve_node (embedding + hybrid search DB): {time.perf_counter() - t0:.2f}s")
    return {"raw_candidates": candidates}

# 3. Node: Cross-Encoder Re-ranking
async def arerank_node(state: RAGState) -> Dict[str, Any]:
    t0 = time.perf_counter()
    query = state["query"]
    candidates = state["raw_candidates"]

    # Offload the PyTorch CPU compute to a worker thread
    top_chunks = await asyncio.to_thread(
        rerank_chunks,
        query,
        candidates,
        top_n=3
    )

    print(f"[TIMING] rerank_node (cross-encoder re-ranking): {time.perf_counter() - t0:.2f}s")
    return {"reranked_chunks": top_chunks}

#def rerank_node(state: RAGState) -> Dict[str, Any]:
#    t0 = time.perf_counter()
#    query = state["query"]
#    candidates = state["raw_candidates"]
#    top_chunks = rerank_chunks(query, candidates, top_n=3)
#    print(f"[TIMING] rerank_node (cross-encoder re-ranking): {time.perf_counter() - t0:.2f}s")
#    return { "reranked_chunks": top_chunks }

# 4. Node: Prompt Construction and Generation
async def generate_node(state: RAGState) -> Dict[str, Any]:
    t0 = time.perf_counter()
    query = state["query"]
    chunks = state["reranked_chunks"]


    # Build context blocks citing source file and header
    # Provide explicit numeric indices for the LLM to reference (idx)
    context_blocks = []
    for idx, c in enumerate(chunks, start=1):
        context_blocks.append(
            f"--- Context [{idx}] ---\n"
            f"Source: {c['source_file']}\n"
            f"Section: {c['header'] or 'General'}\n"
            f"Content:\n{c['content'].strip()}"
        )
    formatted_context = "\n\n".join(context_blocks)

    system_instruction = (
        "You are an expert technical assistant for the Zustand state management library.\n"
        "Answer the user's question accurately using ONLY the provided documentation context blocks.\n"
        "Populate 'cited_indices' with the block numbers ([1], [2], etc.) that you utilized to answer.\n"
        "Provide clear code examples when appropriate.\n"
        "If the context does not contain enough information to answer, state that clearly in the answer."
    )

    user_prompt = (
        f"Context Blocks:\n\n{formatted_context}\n\n"
        f"User Question: {query}"
    )

    # -------------------------------------------------------------
    # Connect your preferred LLM here. Example pseudo-call:
    # response = llm.invoke(full_prompt)
    # answer_text = response.content
    # -------------------------------------------------------------
    messages= [
        SystemMessage(content=system_instruction),
        HumanMessage(content=user_prompt)
    ]

    # Model returns an instance of RAGResponseEnvelope
    # NOTE: Changed 'invoke' to 'ainvoke', to support non-blocking async API call to Gemini.
    envelope: RAGResponseEnvelope = await structured_llm.ainvoke(messages)


    #Map the returned integer indices back to chunk metadata
    resolved_citations = []
    for idx in envelope.cited_indices:
        # Array is 0-indexed, prompts were 1-indexed
        list_idx = idx - 1
        if 0 <= list_idx < len(chunks):
            chunk = chunks[list_idx]
            resolved_citations.append({
                "citation_index":idx,
                "source_file": chunk["source_file"],
                "header": chunk["header"],
                "preview":chunk["content"].strip()[:150] + "..."
            })
    print(f"[TIMING] generate_node (Gemini API Network Call): {time.perf_counter() - t0:.2f}s")
    return {
        "final_response": {
            "answer": envelope.answer,
            "citations": resolved_citations
        }
    }

# 5. Build and compile the graph.
workflow = StateGraph(RAGState)
workflow.add_node("retrieve", retrieve_node)
workflow.add_node("rerank", arerank_node)
workflow.add_node("generate", generate_node)

workflow.add_edge(START, "retrieve")
workflow.add_edge("retrieve", "rerank")
workflow.add_edge("rerank", "generate")
workflow.add_edge("generate", END)

rag_app = workflow.compile()

#if __name__ == "__main__":
#    test_input = {"query": "How to persist state to local storage with middleware"}
#    result = rag_app.invoke(test_input)
#    print("\n--- LangGraph Pipeline Run Completed ---")
#    print(f"Retrieved Candidates: {len(result['raw_candidates'])}")
#    print(f"Re-ranked Chunks Selected: {len(result['reranked_chunks'])}")
#
#    response = result["final_response"]
#    print("\nAnswer:\n", response["answer"])
#    print("\nCitations:")
#    for cit in response["citations"]:
#        print(f"  [{cit['citation_index']}] {cit['source_file']} -> {cit['header']}")
