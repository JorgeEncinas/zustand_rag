import os
import json
import time
from typing import List, Dict, Any
from datasets import Dataset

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

# 1. Initialize Judge Models for Ragas
# Ragas uses an LLM to JUDGE FAITHFULNESS/RELEVANCE;
# and an Embedding Model for SEMANTIC SIMILARITY.
evaluator_llm = ChatGoogleGenerativeAI(
    model="gemini-3.6-flash",
    api_key=os.environ["GEMINI_API_KEY"],
    request_timeout=60.0,
    max_retries=2   
)

evaluator_embeddings = GoogleGenerativeAIEmbeddings(
    model="models/text-embedding-004",
    google_api_key=os.environ["GEMINI_API_KEY"]
)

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

def main():
    with open("tests/test_dataset.json", "r") as f:
        samples = json.load(f)

    user_inputs = []
    responses = []
    retrieved_contexts = []
    references = []
    metadata_logs = []

    print(f"--- Running {len(samples)} Benchmark Queries through CRAG Pipeline ---")

    for i, item in enumerate(samples):
        query = item["user_input"]
        print(f"\n[{i+1}/{len(samples)}] Query: '{query}'")
        t0 = time.perf_counter()

        output = run_pipeline(query)
        duration = time.perf_counter() - t0

        user_inputs.append(query)
        responses.append(output["answer"])
        retrieved_contexts.append(output["contexts"])
        references.append(item["reference"])

        metadata_logs.append({
            "query": query,
            "duration": round(duration, 2),
            "retries": output["retries"],
            "score": output["final_relevance_score"]
        })
        print((
            f"    Done in {duration:.2f}s\n"
            f"Retries: {output['retries']}\n"
            f"Score: {output['final_relevance_score']:.2f}"
        ))

    # Build HuggingFace Dataset
    dataset_dict = {
        "user_input": user_inputs,
        "response": responses,
        "retrieved_contexts": retrieved_contexts,
        "reference": references
    }
    eval_dataset = Dataset.from_dict(dataset_dict)

    print("\n--- Running Ragas Evaluation Metrics ---")
    results = evaluate(
        dataset=eval_dataset,
        metrics=[
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall
        ],
        llm=evaluator_llm,
        embeddings=evaluator_embeddings
    )

    print("\n" + "=" * 50)
    print("CRAG BENCHMARK RESULTS")
    print("=" * 50)
    df = results.to_pandas()

    # Merge execution metadata for scannability
    for key in ["duration", "retries", "score"]:
        df[key] = [m[key] for m in metadata_logs]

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