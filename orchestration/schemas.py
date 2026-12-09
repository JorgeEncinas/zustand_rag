from typing import List, Literal
from pydantic import BaseModel, Field

# =====================================================================
# 1. Schemas & Models
# =====================================================================

# Score-based Corrective RAG (CRAG)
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
    #improved_query: str = Field(
    #    description="A focused, keyword-rich search query designed to retrieve missing technical details from Zustand docs."
    #)
    improved_dense_query: str = Field(
        description=(
            "A concise, self-contained natural-language search query (8-16 words) "
            "preserving the Original Goal while targeting the missing details for "
            "dense semantic embedding retrieval."
        )
    )
    improved_sparse_query: str = Field(
        description=(
            "2 to 5 high-signal Zustand API terms, function names, or exact quoted phrases "
            "separated by OR (e.g., 'Redux OR Valtio OR Jotai OR comparison' or "
            "'createStore OR \"useStore\" OR Context') for PostgreSQL websearch_to_tsquery. "
            "No filler words or punctuation."
        )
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
    initial_sparse_query: str | None = Field(
        default=None,
        description=(
            "When route is 'retrieve_docs', strip conversational filler from the user's "
            "question and keep ONLY the 2 to 3 core technical nouns, APIs, or concepts "
            "separated by spaces (which PostgreSQL websearch_to_tsquery matches with AND). "
            "Do NOT use OR or invent synonyms. Examples: "
            "'persist partialize' | 'PositionStoreProvider' | 'Next.js hydration' | 'TypeScript Jest'."
        )
    )
