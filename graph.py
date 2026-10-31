import os
from dotenv import load_dotenv

load_dotenv()

from typing import List, Dict, Any, TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage

from search import hybrid_search
from rerank import rerank_chunks

# 0. Initialize the Gemini model
# Needs GEMINI_API_KEY from environment variables.
llm = ChatGoogleGenerativeAI(
    model="gemini-3.6-flash",
    # Below argument is being ignored.
    #temperature=0.2 # Low temperature ensures strict factual grounding.
)


# 1. Define the shared state structure
class RAGState(TypedDict):
    query: str
    raw_candidates: List[Any]
    reranked_chunks: List[Dict[str, Any]]
    answer: str

# 2. Node: Hybrid Retrieval
def retrieve_node(state: RAGState) -> Dict[str, Any]:
    query = state["query"]
    # Fetch candidate pool (e.g. top 15 candidates)
    candidates = hybrid_search(query, top_k=15, fetch_k=30)
    return {"raw_candidates": candidates}

# 3. Node: Cross-Encoder Re-ranking
def rerank_node(state: RAGState) -> Dict[str, Any]:
    query = state["query"]
    candidates = state["raw_candidates"]
    top_chunks = rerank_chunks(query, candidates, top_n=3)
    return { "reranked_chunks": top_chunks }

# 4. Node: Prompt Construction and Generation
def generate_node(state: RAGState) -> Dict[str, Any]:
    query = state["query"]
    chunks = state["reranked_chunks"]

    # Build context blocks citing source file and header
    context_blocks = []
    for idx, c in enumerate(chunks, start=1):
        context_blocks.append(
            f"--- Context [{idx}] ---\n"
            f"Source: {c['source_file']}\n"
            f"Section: {c['header'] or 'General'}\n"
            f"Content:\n{c['content'.strip()]}"
        )
    formatted_context = "\n\n".join(context_blocks)

    system_instruction = (
        "You are an expert technical documentation assistant for the Zustand state management library.\n"
        "Answer the user's question accurately using ONLY the provided documentation context.\n"
        "Always provide clear code snippets if applicable.\n"
        "Cite the relevant source file or section when referencing APIs.\n"
        "If the documentation does not contain enough information to answer the question, state that clearly."
    )

    user_prompt = (
        f"Context from Zustand Documentation:\n\n"
        f"{formatted_context}\n\n"
        f"User Question: {query}\n\n"
        f"Helpful, grounded answer:"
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
    response = llm.invoke(messages)

    # Inspect raw response structure
    #print("Type of response.content:", type(response.content))
    #print("Raw content:", repr(response.content)[:300])
    #print("Additional kwargs:", response.additional_kwargs)
    #print("Response metadata:", response.response_metadata)

    # Handle both string responses and structured list content blocks
    if isinstance(response.content, list):
        answer_text = "".join(
            part.get("text", "") if isinstance(part, dict) else getattr(part, "text", str(part))
            for part in response.content
        )
    else:
        answer_text = str(response.content)

    return {"answer": answer_text}

# 5. Build and compile the graph.
workflow = StateGraph(RAGState)
workflow.add_node("retrieve", retrieve_node)
workflow.add_node("rerank", rerank_node)
workflow.add_node("generate", generate_node)

workflow.add_edge(START, "retrieve")
workflow.add_edge("retrieve", "rerank")
workflow.add_edge("rerank", "generate")
workflow.add_edge("generate", END)

rag_app = workflow.compile()

if __name__ == "__main__":
    test_input = {"query": "How to persist state to local storage with middleware"}
    result = rag_app.invoke(test_input)
    print("\n--- LangGraph Pipeline Run Completed ---")
    print(f"Retrieved Candidates: {len(result['raw_candidates'])}")
    print(f"Re-ranked Chunks Selected: {len(result['reranked_chunks'])}")
    print(f"\nPrompt / Generation Preview:\n{result['answer']}")
