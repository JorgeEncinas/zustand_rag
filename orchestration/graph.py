import os
import time
from dotenv import load_dotenv
import re

load_dotenv()

from typing import Dict, Any
from langgraph.graph import StateGraph, END

from langchain_core.messages import SystemMessage, HumanMessage

from retrieval.search import hybrid_search
from retrieval.rerank import rerank_chunks
from orchestration.schemas import (
    DocumentRelevanceEvaluation,
    TargetedQueryRewrite,
    RAGResponseEnvelope,
    RouteDecision
)
from config import (
    MAX_RETRIES,
    TOP_N_CHUNKS,
    COMMON_PINGS,
    TOP_K_HYBRID_SEARCH_RESULTS
)
from orchestration.helpers import safe_llm_invoke
from orchestration.workflow import (
    route_initial_intent,
    evaluate_retrieval_routing
)
from orchestration.models import (
    router_llm,
    evaluator_llm,
    rewriter_llm,
    generator_llm
)
from orchestration.state import RAGState

api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

# =====================================================================
# 4. Node Definitions
# =====================================================================

def intent_guardrail_node(state: RAGState) -> Dict[str, Any]:
    query = state["original_query"].strip()
    query_lower = query.lower()

    # --- TIER 1: Deterministic Heuristic Gate (0ms, 0 tokens) ---
    cleaned = re.sub(r"[^\w\s]", "", query_lower)
    if len(cleaned) <= 3 or cleaned in COMMON_PINGS:
        return {
            "route_decision": "conversational",
            "final_response": {
                "answer": (
                    "Hello! I am your technical assistant for the Zustand state management library. "
                    "How can I help you with your stores, middleware, or state patterns today?"
                ),
                "citations": [],
                "evaluation": {
                    "score": 1.0,
                    "retries": 0
                }
            }
        }

    # --- TIER 2: Semantic Intent Gate (Structured LLM Call) --- 
    t0 = time.perf_counter()
    prompt = [
        SystemMessage(
            content =(
                "You are an intent router for a Zustand (React state management) documentation assistant.\n"
                "Classify the user's message into one of three routes:\n"
                "- 'retrieve_docs': ANY question about Zustand, React/TypeScript state management, stores "
                "(e.g., create, getState, setState, selectors, slices, context providers with stores), "
                "middleware (persist, immer, devtools, subscribeWithSelector), testing stores, or "
                "comparisons between Zustand and other state libraries (Redux, Jotai, Valtio, Recoil). "
                "IMPORTANT: Users often omit the word 'Zustand' and refer to custom store names (e.g., "
                "'useBearStore', 'personStore') or React patterns from the docs. When in doubt, ALWAYS choose 'retrieve_docs'.\n"
                "- 'conversational': Greetings, thanks, or meta-questions about what you can do.\n"
                "- 'out_of_scope': ONLY queries completely unrelated to frontend/React/JavaScript state management "
                "(e.g., cooking recipes, Python backend scripts, general trivia)."
            )
        ),
        HumanMessage(content=f"User Message: {query}")
    ]

    decision: RouteDecision = safe_llm_invoke(router_llm, prompt) #router_llm.invoke(prompt)
    print(f"[TIMING] intent_guardrail_node: {time.perf_counter() - t0:.2f}s | Route: {decision.route}")

    if decision.route in ("conversational", "out_of_scope"):
        fallback_msg = decision.direct_reply or (
            "I am specialized strictly in the Zustand state management library. "
            "Please ask a question related to Zustand stores, actions, middleware, or patterns."
        )
        return {
            "route_decision": decision.route,
            "final_response": {
                "answer": fallback_msg,
                "citations": [],
                "evaluation": {
                    "score": 0.0,
                    "retries": 0
                }
            }
        }

    return {
        "route_decision": "retrieve_docs",
        "current_sparse_query": decision.initial_sparse_query or state["original_query"]
    }

# 2. Node: Hybrid Retrieval
def retrieve_node(state: RAGState) -> Dict[str, Any]:
    t0 = time.perf_counter()
    dense_query = state["current_dense_query"]
    sparse_query = state["current_sparse_query"]
    # Fetch candidate pool (e.g. top 15 candidates)
    candidates = hybrid_search(
        dense_query,
        sparse_query,
        top_k=TOP_K_HYBRID_SEARCH_RESULTS,
        fetch_k=30
    )
    print(f"[TIMING] retrieve_node (embedding + hybrid search DB): {time.perf_counter() - t0:.2f}s")
    return {"raw_candidates": candidates}

# 3. Node: Cross-Encoder Re-ranking
def rerank_node(state: RAGState) -> Dict[str, Any]: #async removed
    t0 = time.perf_counter()
    query = state["original_query"] #Note that this is still evaluating relevance on the human's question, not the re-written query.
    if state["retry_count"] > 0:
        query = f"{state['original_query']} \n {state['current_dense_query']}"
    candidates = state["raw_candidates"]

    top_chunks = rerank_chunks(
        query,
        candidates,
        top_n=TOP_N_CHUNKS
    )

    print(f"[TIMING] rerank_node (cross-encoder re-ranking): {time.perf_counter() - t0:.2f}s")
    return {"reranked_chunks": top_chunks}

# NEW: Evaluate documents node
def evaluate_documents_node(state: RAGState) -> Dict[str, Any]:
    t0 = time.perf_counter()
    query = state["original_query"]
    chunks = state["reranked_chunks"]

    context_preview = "\n\n".join(
        f"[{idx+1}] File: {c.get('source_file')}\nSection: {c.get('header')}\nSnippet: {c.get('content', '')[:2000]}..."
        for idx, c in enumerate(chunks)
    )

    prompt = [
        SystemMessage(
            content=(
                "You are an evaluator assessing whether retrieved documentation contains sufficient "
                "factual information and API references to answer a user's question about Zustand.\n\n"
                "Evaluation Guidelines:\n"
                "- Assign a relevance score from 0.0 to 1.0.\n"
                "- Multi-Chunk Synthesis: Award 0.70 or higher if the retrieved chunks collectively "
                "provide the necessary concepts, library names, options, or syntax patterns to construct "
                "the answer, even if no single chunk contains the exact combined example.\n"
                "- Reserve scores below 0.70 strictly for cases where a critical concept, API signature, "
                "or configuration mechanism is genuinely absent from all retrieved snippets.\n"
                "- If the context is insufficient, list ONLY the specific concepts from the User Question "
                "that are missing; do not invent generic missing APIs."
            )
        ),
        HumanMessage(
            content=f"User Question: {query}\n\nRetrieved Documentation:\n{context_preview}"
        )
    ]

    evaluation: DocumentRelevanceEvaluation = safe_llm_invoke(evaluator_llm, prompt) #evaluator_llm.invoke(prompt)

    print(
        f"[TIMING] evaluate_documents_node: {time.perf_counter() - t0:.2f}s\n"
        f"Score: {evaluation.relevance_score:.2f}\n"
        f"Missing: {evaluation.unanswered_aspects}\n"
        f"Reason: {evaluation.reasoning}\n"
    )

    return {
        "relevance_score": evaluation.relevance_score,
        "unanswered_aspects": evaluation.unanswered_aspects
    }

def rewrite_query_node(state: RAGState) -> Dict[str, Any]:
    t0 = time.perf_counter()
    current_retry = state.get("retry_count", 0) + 1
    original_query = state.get("original_query", "")
    missing = state.get("unanswered_aspects", [])
    missing_str = ", ".join(missing) if missing else "Specific technical implementation details"

    prompt = [
        SystemMessage(
            content=(
                "You are a technical search query optimizer for Zustand documentation.\n"
                "The previous retrieval did not fully answer the user's Original Goal.\n"
                "Produce TWO specialized queries from the missing details:\n"
                "1. dense_query: A concise natural-language question/phrase (8-16 words) for "
                "semantic vector search. ALWAYS preserve the core subject of the Original Goal—"
                "never replace it with generic API terms like 'create store getState setState' "
                "unless asked.\n"
                "2. sparse_query: 2 to 5 concrete Zustand keywords, API names, or exact quoted "
                "phrases connected with OR for PostgreSQL websearch_to_tsquery (remember that "
                "space-separated words require ALL terms to match, so use OR between synonyms/alternatives).\n"
                "Examples:\n"
                "- 'other state management libraries' -> "
                "dense_query: 'How does Zustand compare to Redux, Valtio, Jotai, and Recoil?' | "
                "sparse_query: 'comparison OR Redux OR Valtio OR Jotai'\n"
                "- 'context provider' -> "
                "dense_query: 'How to initialize Zustand store with React Context and Provider' | "
                "sparse_query: 'createStore OR useStore OR Context OR Provider'"
            )
        ),
        HumanMessage(
            content=(
                f"Original Goal: {original_query}\n"
                f"Potentially Missing Details: {missing_str}\n"
                f"Previous Dense Query: {state['current_dense_query']}\n"
                f"Previous Sparse Query: {state['current_sparse_query']}"
            )
        ),
    ]

    result: TargetedQueryRewrite = safe_llm_invoke(
        rewriter_llm,
        prompt,
    )  #rewriter_llm.invoke(prompt)

    print(
        f"[TIMING] rewrite_query_node: {time.perf_counter() - t0:.2f}s\n"
        f"Attempt {current_retry}/{MAX_RETRIES}\n"
        f"New Dense Query: '{result.improved_dense_query}'\n"
        f"New Sparse Query: '{result.improved_sparse_query}'"
    )

    return {
        "current_dense_query": result.improved_dense_query,
        "current_sparse_query": result.improved_sparse_query,
        "retry_count": current_retry
    }

# 4. Node: Prompt Construction and Generation
def generate_node(state: RAGState) -> Dict[str, Any]:
    t0 = time.perf_counter()
    query = state["original_query"]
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
        "Populate 'cited_indices' with the block numbers ([1], [2], etc.) that directly support your statements.\n"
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
    envelope: RAGResponseEnvelope = safe_llm_invoke(generator_llm, messages) #generator_llm.invoke(messages)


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
            "citations": resolved_citations,
            "evaluation": {
                "score": state.get("relevance_score", 0.0),
                "retries": state.get("retry_count", 0)
            }
        }
    }

workflow = StateGraph(RAGState)

workflow.add_node("intent_guardrail_node", intent_guardrail_node)
workflow.add_node("retrieve_node", retrieve_node)
workflow.add_node("rerank_node", rerank_node)
workflow.add_node("evaluate_documents_node", evaluate_documents_node)
workflow.add_node("rewrite_query_node", rewrite_query_node)
workflow.add_node("generate_node", generate_node)

# Entry and Linear retrieval/rerank/evaluate pass. Changed to the GUARDRAIL to avoid needless retrieval.
workflow.set_entry_point("intent_guardrail_node")

workflow.add_edge("retrieve_node", "rerank_node")
workflow.add_edge("rerank_node", "evaluate_documents_node")

# Conditional routing for the GUARDRAIL evaluatino
workflow.add_conditional_edges(
    "intent_guardrail_node",
    route_initial_intent,
    {
        "retrieve_node": "retrieve_node",
        END: END
    }
)

# Conditional routing based on the score threshold
workflow.add_conditional_edges(
    "evaluate_documents_node",
    evaluate_retrieval_routing,
    {
        "generate_node": "generate_node",
        "rewrite_query_node":"rewrite_query_node"
    }
)

# Cycle back: rewrite -> retrieve
workflow.add_edge("rewrite_query_node", "retrieve_node")

# Terminal node
workflow.add_edge("generate_node", END)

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

# TODO:
# 1) Ragas
# Would allow us to tune hyperparameters such as:
# - the 0.70 confidence threshold
# - The rrf_k=60
# - Top K
# With Statistical Confidence!
# ---
# 2) Multi-turn Conversational Memory & State Persistence
# ---
# 3) Server-Sent Events (SSE) Streaming & Frontend Interface.
#   Stream Graph Updates
#   Stream the generated Markdown & TypeScript code chunks in real time once "generate_node" begins
#   Build a responsive Chat Interface with:
#   - A live timeline/stepper visualizing the CRAG loop's internal steps
#   - Syntax-highlighted code blocks for TypeScript store definitions
#   - Expandable citation cards showing the exact source markdown paths
#     and headers used to construct the answer.