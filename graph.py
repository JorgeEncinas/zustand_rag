import os
import time
from dotenv import load_dotenv
from pydantic import BaseModel, Field
import re

load_dotenv()

from typing import List, Dict, Any, TypedDict, Annotated, Literal
from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from search import hybrid_search
from rerank import rerank_chunks

api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

CONFIDENCE_THRESHOLD = 0.70
MAX_RETRIES = 1 # Save on LLM calls.
TOP_N_CHUNKS = 3
COMMON_PINGS = {"ping", "pong", "test", "hello", "hi", "hey", "hola", "thanks", "thank you"}
# =====================================================================
# 0. Key Functions for Various Purposes
# =====================================================================

#Deduplication Reducer (Pool candidates, merging new candidates and existing ones.)
def merge_candidates(existing: List[Any], new_items: List[Any]) -> List[Any]:
    """Combines candidate pools across retries and deduplicates by chunk ID."""
    if not existing:
        return new_items

    # candidate[0] is candidate ID in your SQL tuple (id, source_file, header, content, ...)
    seen_ids = {c[0] for c in existing}
    combined = list(existing)

    for item in new_items:
        if item[0] not in seen_ids:
            seen_ids.add(item[0])
            combined.append(item)

    return combined

def route_initial_intent(state: RAGState) -> str:
    # If chitchat or out-of-scope, short-circuit straight to END
    if state.get("route_decision") in ("conversational", "out_of_scope"):
        return END
    return "retrieve_node"

def is_rate_limit_error(exception: BaseException) -> bool:
    """ Detects 429 RESOURCE_EXHAUSTED from Google Gemini API."""
    err_str = str(exception).lower()
    return "429" in err_str or "resource_exhausted" in err_str or "quota" in err_str

@retry(
    retry=retry_if_exception_type(Exception),
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=2, min=3, max=15),
    reraise=True
)
def safe_llm_invoke(llm_runnable, prompt):
    """Executes an LLM call with exponential backoff on 429 rate limit bursts."""
    try:
        return llm_runnable.invoke(prompt)
    except Exception as e:
        if is_rate_limit_error(e):
            print(f"[RATE LIMIT] 429 encountered. Backing off before retrying...")
        raise e

# =====================================================================
# 1. Schemas & Models
# =====================================================================

# Score-bsed Corrective RAG (CRAG)
# This uses a continuous confidence score ([0.0, 1.0])
class DocumentRelevanceEvaluation(BaseModel):
    """Calibrated score and qualitative gap analysis for retrieved docs."""
    relevance_score: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "Relevance and sufficiency score from 0.0 to 1.0. "
            "0.0-0.3: Irrelevant or wrong topic. "
            "0.4-0.6: Mentions relevant concepts but missing exact API usage/solution. "
            "0.7-1,9; Contains clear, specific documentation to directly answer the query."
        )
    )
    unanswered_aspects: List[str] = Field(
        default_factory=list,
        description="Specific technical details, API methods, or configuration patterns required by the query that are absent in the context."
    )
    reasoning: str = Field(
        description="Brief justification for the assigned score."
    )

class TargetedQueryRewrite(BaseModel):
    """Refined search query targeted at missing documentation aspects."""
    improved_query: str = Field(
        description="A focused, keyword-rich search query designed to retrieve missing technical details from Zustand docs."
    )

class RAGResponseEnvelope(BaseModel):
    """Final structured generation output."""
    answer: str = Field(
        description="The clear, grounded answer in Markdown formatting. Do not include raw source citations in prose."
    )
    cited_indices: List[int] = Field(
        default_factory=list,
        description="1-based integer indices (e.g. [1, 2]) of the context blocks used to build the answer."
    )

# --- Routing Schema ---
class RouteDecision(BaseModel):
    """Classifies user intent to determine whether documentation retrieval is necessary."""
    route: Literal["retrieve_docs", "conversational", "out_of_scope"] = Field(
        description=(
            "'retrieve_docs' for technical questions requiring Zustand documentation.\n"
            "'conversational' for greetings, conversational pleasantries, or acknowledgments.\n"
            "'out_of_scope' for queries completely unrelated to React, state management, or Zustand (e.g. general trivia, recipes, other tech)."
        )
    )
    direct_reply: str = Field(
        default="",
        description="A polite, direct response if the route is 'conversational' or 'out_of_scope'. Empty if 'retrieve_docs'."
    )

# =====================================================================
# 2. LLMs & Threshold Configuration
# =====================================================================

# 2. Attach structured output to the model
raw_llm = ChatGoogleGenerativeAI(
    model="gemini-3.6-flash",
    api_key=api_key,
    request_timeout=30.0,
    max_retries=1
)
fast_llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    api_key=api_key,
    request_timeout=20.0,
    max_retries=1
)

# Bind using Fast LLM
router_llm = fast_llm.with_structured_output(RouteDecision)
evaluator_llm = fast_llm.with_structured_output(DocumentRelevanceEvaluation)
rewriter_llm = fast_llm.with_structured_output(TargetedQueryRewrite)

#evaluator_llm = raw_llm.with_structured_output(DocumentRelevanceEvaluation)
#rewriter_llm = raw_llm.with_structured_output(TargetedQueryRewrite)
generator_llm = raw_llm.with_structured_output(RAGResponseEnvelope)
#raw_llm.with_structured_output(RouteDecision)

# =====================================================================
# 3. State Schema
# =====================================================================

# 1. Define the shared state structure
class RAGState(TypedDict):
    original_query: str
    current_query: str
    retry_count: int
    relevance_score: float
    unanswered_aspects: List[str]
    # Annotated tells LangGraph to run `merge_candidates` instead of overwriting:
    raw_candidates: Annotated[List[Any], merge_candidates]
    reranked_chunks: List[Dict[str, Any]]
    final_response: Dict[str, Any]
    # Decide whether retrieval is appropriate
    route_decision: str # "retrieve_docs" | "conversational" | "out_of_scope"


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
                "You are an intent classifier for a technical support assistant specialized exclusively "
                "in the Zustand state management library for React.\n"
                "Determine if the user's message needs Zustand documentation retrieval, is conversational chitchat, "
                "or is completely out of scope."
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
        "route_decision": "retrieve_docs"
    }

# 2. Node: Hybrid Retrieval
def retrieve_node(state: RAGState) -> Dict[str, Any]:
    t0 = time.perf_counter()
    query = state["current_query"]
    # Fetch candidate pool (e.g. top 15 candidates)
    candidates = hybrid_search(query, top_k=15, fetch_k=30)
    print(f"[TIMING] retrieve_node (embedding + hybrid search DB): {time.perf_counter() - t0:.2f}s")
    return {"raw_candidates": candidates}

# 3. Node: Cross-Encoder Re-ranking
def rerank_node(state: RAGState) -> Dict[str, Any]: #async removed
    t0 = time.perf_counter()
    query = state["original_query"] #Note that this is still evaluating relevance on the human's question, not the re-written query.
    candidates = state["raw_candidates"]

    # Offload the PyTorch CPU compute to a worker thread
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
        f"[{idx+1}] File: {c.get('source_file')}\nSection: {c.get('header')}\nSnippet: {c.get('content', '')[:300]}..."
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
                "provide the necessary concepts, options, and syntax patterns to construct the answer, "
                "even if no single chunk contains the exact combined example.\n"
                "- Reserve scores below 0.70 strictly for cases where a critical API concept, option, "
                "or configuration mechanism is genuinely absent from all retrieved snippets.\n"
                "- If the context is insufficient, list the exact technical concepts or API signatures "
                "that are missing."
                #"You are an evaluator assessing whether retrieved documentation contains sufficient "
                #"factual information and API references to answer a user's question about Zustand.\n"
                #"Assign a relevance score from 0.0 to 1.0. If the context does not fully answer the "
                #"prompt, list the exact technical concepts or API signatures that are missing." 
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
            content = (
                "You are a technical search query optimizer for Zustand documentation. "
                "The previous retrieval failed to return documentation covering specific details. "
                "Formulate a focused, keyword-rich search query targeting the missing concepts."
            )
        ),
        HumanMessage(
            content = (
                f"Original Goal: {original_query}\n"
                f"Missing Information: {missing_str}\n"
                f"Previous Query: {state['current_query']}"
            )
        ),
    ]

    result: TargetedQueryRewrite = safe_llm_invoke(rewriter_llm, prompt) #rewriter_llm.invoke(prompt)

    print(
        f"[TIMING] rewrite_query_node: {time.perf_counter() - t0:.2f}s\n"
        f"Attempt {current_retry}/{MAX_RETRIES}\n"
        f"New Query: '{result.improved_query}'"
    )

    return {
        "current_query": result.improved_query,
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

# =====================================================================
# 5. Conditional Routing & Graph Assembly
# =====================================================================

def evaluate_retrieval_routing(state: RAGState) -> str:
    score = state.get("relevance_score", 0.0)
    retries = state.get("retry_count", 0)

    # High confidence match -> proceed straight to generation
    if score >= CONFIDENCE_THRESHOLD:
        return "generate_node"

    # Context is incomplete, but we have retry budget remaining
    if retries < MAX_RETRIES:
        return "rewrite_query_node"

    # Retries exhausted -> generate with available context
    # (model will acknowledge missing info)
    return "generate_node"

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