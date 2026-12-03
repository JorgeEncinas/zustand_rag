from typing import List, Dict, Any, Annotated, TypedDict

# =====================================================================
# 3. State Schema
# =====================================================================


# Function kept in this file to avoid circular import error.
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

# 1. Define the shared state structure
class RAGState(TypedDict):
    original_query: str
    current_dense_query: str
    current_sparse_query: str
    retry_count: int
    relevance_score: float
    unanswered_aspects: List[str]
    # Annotated tells LangGraph to run `merge_candidates` instead of overwriting:
    raw_candidates: Annotated[List[Any], merge_candidates]
    reranked_chunks: List[Dict[str, Any]]
    final_response: Dict[str, Any]
    # Decide whether retrieval is appropriate
    route_decision: str # "retrieve_docs" | "conversational" | "out_of_scope"