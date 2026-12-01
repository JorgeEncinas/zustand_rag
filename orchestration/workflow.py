from typing import List, Any
from langgraph.graph import END
from config import (
    CONFIDENCE_THRESHOLD,
    MAX_RETRIES
)
from state import RAGState

# =====================================================================
# 0. Key Functions for Graph flow purposes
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