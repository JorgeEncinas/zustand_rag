import os
import json
import time
from typing import List, Dict, Any
from pydantic import BaseModel, Field
import pandas as pd

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall
)
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings
)

# Import your compiled LangGraph app
from graph import rag_app

# 0. Structured Evaluator Schema ---
class RagasEvaluation(BaseModel):
    faithfulness: float = Field(
        ge=0.0, le=1.0,
        description=(
            "1.0 if all claims in the response are grounded in the retrieved contexts. "
            "Penalize if claims are ungrounded or hallucinated."
        )
    )
    answer_relevancy: float = Field(
        ge=0.0, le=1.0,
        description=(
            "1.0 if the response directly and completely answers the user "
            "question without extraneous fluff."
        )
    )
    context_recall: float = Field(
        ge=0.0, le=1.0,
        description="1.0 if the retrieved contexts contain all the necessary "
        "ground-truth facts present in the reference answer."
    )
    context_precision: float = Field(
        ge=0.0, le=1.0,
        description="1.0 if the most relevant chunks are prioritized at the top of the context list without noise."
    )
    critique: str = Field(description="Brief assessment of the scores.")
    

# 1. Initialize Judge Models for Ragas
# Ragas uses an LLM to JUDGE FAITHFULNESS/RELEVANCE;
# and an Embedding Model for SEMANTIC SIMILARITY.
judge_raw_llm = ChatGoogleGenerativeAI(
    model="gemini-3.6-flash",
    api_key=os.environ["GEMINI_API_KEY"],
    request_timeout=60.0,
    max_retries=2   
)
judge_llm = judge_raw_llm.with_structured_output(RagasEvaluation)

#evaluator_embeddings = GoogleGenerativeAIEmbeddings(
#    model="models/text-embedding-004",
#    google_api_key=os.environ["GEMINI_API_KEY"]
#)

def run_pipeline(query: str) -> Dict[str, Any]:
    """Runs a single query through the CRAG graph and extracts Ragas inputs."""
    initial_state = {
        "original_query": "ping",
        "current_query": "ping",
        "retry_count": 0,
        "relevance_score": 0.0,
        "unanswered_aspects": [],
        "raw_candidates": [],
        "reranked_chunks": [],
        "final_response": {},
        "route_decision":"retrieve_docs"
    }

    result = rag_app.invoke(initial_state)

    answer = result.get(
        "final_response", {}
    ).get(
        "answer", ""
    )

    retries = result.get(
        "final_response", {}
    ).get(
        "evaluation", {}
    ).get(
        "retries", 0
    )

    score = result.get(
        "relevance_score", 0.0
    )

    # Extract chunk contents passed to generation
    # Ragas expects context as a list of strings: 
    # [chunk_text_1, chunk_text_2, ...]
    contexts = [
        chunk["content"] if isinstance(chunk, dict) else chunk[3] #Since the fourth entry should be the content.
        for chunk in result.get("reranked_chunks", [])
    ]

    return {
        "answer": answer,
        "contexts": contexts,
        "retries": retries,
        "final_relevance_score": score
    }

# 3. Metric Evaluation Step.
def evaluate_sample(query: str, response: str, contexts: List[str], reference: str) -> RagasEvaluation:
    context_str = "\n\n---\n\n".join(contexts) if contexts else "NO CONTEXT RETRIEVED (Handled by guardrail/fallback)"

    prompt = [
        SystemMessage(
            content=(
                "You are an impartial benchmark judge evaluating a Retrieval-Augmented Generation (RAG) system.\n"
                "Evaluate the system's performance across four criteria on a 0.0 to 1.0 scale:\n"
                "1. Faithfulness: Is the response factually grounded ONLY in the retrieved contexts?\n"
                "2. Answer Relevancy: Does the response directly address the user's question?\n"
                "3. Context Recall: Do the retrieved contexts cover the reference ground-truth answer?\n"
                "4. Context Precision: Are the retrieved snippets concise and free of irrelevant noise?"
            )
        ),
        HumanMessage(
            content=(
                f"User Question:\n{query}\n\n"
                f"Retrieved Contexts:\n{context_str}\n\n"
                f"Generated Response:\n{response}\n\n"
                f"Ground-Truth Reference:\n{reference}"
            )
        ),
    ]

    return judge_llm.invoke(prompt)

# 4. Main Runner ---
def main():
    test_path = "tests/test_dataset.json"
    with open(test_path, "r") as f:
        samples = json.load(f)

    records = []
    print(f"--- Running {len(samples)} Benchmark Queries through CRAG Pipeline ---")

    for i, item in enumerate(samples):
        query = item["user_input"]
        reference = item["reference"]
        print(f"\n[{i+1}/{len(samples)}] Query: '{query}'")
        t0 = time.perf_counter()

        output = run_pipeline(query)
        duration = time.perf_counter() - t0

        print((
            f"    Done in {duration:.2f}s\n"
            f"Retries: {output['retries']}\n"
            f"Score: {output['final_relevance_score']:.2f}"
        ))

        eval_result: RagasEvaluation = evaluate_sample(
            query=query,
            response=output["answer"],
            contexts=output["contexts"],
            reference=reference
        )

        records.append({
            "query":query,
            "faithfulness": eval_result.faithfulness,
            "answer_relevancy": eval_result.answer_relevancy,
            "context_recall": eval_result.context_recall,
            "retries": output["retries"],
            "relevance_score": output["relevance_score"],
            "duration_sec": round(duration, 2),
            "critique": eval_result.critique
        })


    df = pd.DataFrame(records)

    print("\n" + "=" * 50)
    print("CRAG BENCHMARK RESULTS")
    print("=" * 50)

    print(df[
        [
            "user_input", "faithfulness",
            "answer_relevancy", "context_recall",
            "retries", "duration"
        ]
    ])
    print("-" * 50)
    print("Averages:")
    print(df[
        [
            "faithfulness", "answer_relevancy",
            "context_precision", "context_recall"
        ]
    ].mean())
    print("=" * 50)

    # Save to disk
    df.to_csv("benchmark_results.csv", index=False)
    print("Results saved to benchmark_results.csv")

if __name__ == "__main__":
    main()