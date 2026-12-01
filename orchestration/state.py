from typing import List, Dict, Any, Annotated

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