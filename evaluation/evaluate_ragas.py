import os
import json
import time
import pandas as pd
from typing import List, Dict, Any
from pydantic import BaseModel, Field
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai import (
    ChatGoogleGenerativeAI
)

from dotenv import load_dotenv
load_dotenv()
from utils.net_patch import force_ipv4
force_ipv4()
api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

TEST_FILENAME = "test_multihop_synthetic.json"
TEST_RESULTS_FILENAME = "benchmark_results_2026_12_03_14_56.csv"

# Import your compiled LangGraph app
from orchestration.graph import rag_app

# --- PART 1: Atomic Decomposition Schema (No Scalar Grade Inflation) ---
class ClaimAudit(BaseModel):
    statement: str = Field(
        description=(
            "An individual factual claim or TypeScript/JavaScript "
            " API usage in the response."
        )
    )
    supported_by_context: bool = Field(
        description="True ONLY if explicitly backed by the retrieved chunks."
    )

class AtomicRAGJudge(BaseModel):
    claims: List[ClaimAudit] = Field(
        description=(
            "Decompose the generated response into atomic factual/code "
            "claims and verify each against retrieved contexts"
        )
    )
    sub_questions_addressed: List[bool] = Field(
        description=(
            "For each distinct part of the user's query, "
            "True if directly answered."
        )
    )
    reference_facts_found: List[bool] = Field(
        description=(
            "For each key fact in the ground-truth reference, "
            "True if present in the retrieved contexts."
        )
    )
    top_chunks_relevant: List[bool] = Field(
        description=(
            "For each retrieved chunk in order, "
            "True if it directly helps answer the user's question."
        )
    )
    has_off_topic_bloat: bool = Field(
        description=(
            "True if the response contains substantial "
            "unrequested boilerplate."
        )
    )
    critique: str = Field(
        description=(
            "Concise diagnosis of any retrieval or "
            "generation gaps."
        )
    )

# --- PART 2: Rate-Limited Judge Client ---
def is_transient_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return any(
        k in msg
        for k in ("429", "resource_exhausted", "quota", "timeout", "503", "504", "deadline")
    )

@retry(
    retry=retry_if_exception(is_transient_error),
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=2, min=4, max=20),
    reraise=True
)
def invoke_judge(prompt):
    return llm.invoke(prompt)

# --- Initialize Judge Models for Ragas ---
# Ragas uses an LLM to JUDGE FAITHFULNESS/RELEVANCE;
# and an Embedding Model for SEMANTIC SIMILARITY.
primary_llm = ChatGoogleGenerativeAI(
    model="gemini-3.8-flash",
    api_key=api_key,
    thinking_level="low",
    request_timeout=60.0, #Increased from 45.0 seconds.
    max_retries=2,
    #thinking_level="low"
).with_structured_output(
    AtomicRAGJudge,
    method="json_schema"
)

lite_fallback_llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    api_key=api_key,
    thinking_level="low",
    request_timeout=60.0,
    max_retries=2,
).with_structured_output(
    AtomicRAGJudge,
    method="json_schema"
)

gen4_fallback_llm = ChatGoogleGenerativeAI(
    model="gemini-4-hydrogen",
    api_key=api_key,
    thinking_level="low",
    request_timeout=60.0,
    max_retries=2,
).with_structured_output(
    AtomicRAGJudge,
    method="json_schema"
)

llm = primary_llm.with_fallbacks(
    [
        lite_fallback_llm,
        gen4_fallback_llm
    ]
)


# --- PART 3: Deterministic Metric Computation ---
def compute_scores(audit: AtomicRAGJudge) -> Dict[str, float]:
    faithfulness = (
        sum(c.supported_by_context for c in audit.claims) / len(audit.claims)
        if audit.claims else 1.0
    )
    relevancy_base = (
        sum(audit.sub_questions_addressed) / len(audit.sub_questions_addressed)
        if audit.sub_questions_addressed else 1.0
    )
    answer_relevancy = relevancy_base * (
        0.85 if audit.has_off_topic_bloat else 1.0
    )

    context_recall = (
        sum(audit.reference_facts_found) / len(audit.reference_facts_found)
        if audit.reference_facts_found else 1.0
    )
    # Precision@K weighted by rank position (Ragas Context Precision Formula)
    if audit.top_chunks_relevant and any(audit.top_chunks_relevant):
        precisions_at_k = []
        hits = 0
        for idx, is_rel in enumerate(audit.top_chunks_relevant, start=1):
            if is_rel:
                hits += 1
                precisions_at_k.append(hits / idx)
        context_precision = sum(precisions_at_k) / hits
    else:
        context_precision = 1.0 if not audit.reference_facts_found else 0.0
    
    return {
        "faithfulness": round(faithfulness, 3),
        "answer_relevancy": round(answer_relevancy, 3),
        "context_recall": round(context_recall, 3),
        "context_precision": round(context_precision, 3)
    }

def run_pipeline(query: str) -> Dict[str, Any]:
    """Runs a single query through the CRAG graph and extracts Ragas inputs."""
    initial_state = {
        "original_query": query,
        "current_dense_query": query,
        "current_sparse_query": query,
        "retry_count": 0,
        "relevance_score": 0.0,
        "unanswered_aspects": [],
        "raw_candidates": [],
        "reranked_chunks": [],
        "final_response": {},
        "route_decision":"retrieve_docs"
    }

    result = rag_app.invoke(initial_state)

    final_resp = result.get(
        "final_response", {}
    )
    answer = final_resp.get(
        "answer", ""
    )

    retries = final_resp.get(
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
    print(f"[EVALUATION] Chunks: \n\n {contexts}")

    # NEW: Get sparse and semantic hits
    # Semantic Search is more likely to always hit "fetch_k"
    raw_candidates = result.get("raw_candidates", [])

    sparse_hits_in_pool = sum(
        1 for c in raw_candidates
        if (c.get("sparse_rank") if isinstance(c, dict) else c[6]) is not None
    )
    #dense_hits_in_pool = sum(
    #    1 for c in raw_candidates
    #    if (c.get("dense_rank") if isinstance(c, dict) else c[5]) is not None
    #)

    return {
        "answer": answer,
        "contexts": contexts,
        "retries": retries,
        "final_relevance_score": score,
        "sparse_hits_in_pool":sparse_hits_in_pool,
        #"dense_hits_in_pool":dense_hits_in_pool # Not actually needed.
        "raw_candidate_count": len(raw_candidates)
    }

# 3. Metric Evaluation Step.
def evaluate_sample(
    query: str,
    response: str,
    contexts: List[str],
    reference: str
) -> Dict[str, Any]:
    if contexts:
        numbered_chunks = [
            f"[Chunk {idx}]\n{text}"
            for idx, text in enumerate(contexts, start=1)
        ]
        context_str = "\n\n---\n\n".join(numbered_chunks)
    else:
        context_str = "NO CONTEXT RETRIEVED (Handled by guardrail/fallback)."

    prompt = [
        SystemMessage(
            content=(
                "You are an impartial benchmark judge auditing a Zustand documentation RAG system.\n"
                "Decompose the outputs strictly according to the schema:\n"
                "- claims: Break the Generated Response into individual factual/code statements. "
                "Mark supported_by_context=True ONLY if explicitly backed by Retrieved Contexts "
                "(if no context was retrieved and the response politely declines out-of-scope queries, mark True).\n"
                "- sub_questions_addressed: Check each distinct question/constraint in User Question.\n"
                "- reference_facts_found: Check each key technical fact in Ground-Truth Reference against Retrieved Contexts.\n"
                "- top_chunks_relevant: Evaluate each numbered [Chunk N] in Retrieved Contexts in exact order."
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

    audit: AtomicRAGJudge = invoke_judge(prompt)
    scores = compute_scores(audit)
    return {
        **scores,
        "critique": audit.critique
    }

# 4. Main Benchmark Runner ---
def main():
    test_path = f"tests/{TEST_FILENAME}"
    output_csv = f"benchmarks/ragas/{TEST_RESULTS_FILENAME}"

    with open(test_path, "r", encoding="utf-8") as f:
        samples = json.load(f)

    # Load existing partial results if resuming an interrupted run
    if os.path.exists(output_csv):
        existing_df = pd.read_csv(output_csv)
        records = existing_df.to_dict(orient="records")
        completed_queries = set(existing_df["query"].tolist())
        print(f"--- Resuming Benchmark: {len(completed_queries)}/{len(samples)} already completed ---")
    else:
        records = []
        completed_queries = set()
        print(f"--- Running {len(samples)} Benchmark Queries through CRAG Pipeline ---")

    for i, item in enumerate(samples, start=1):
        query = item["user_input"]
        reference = item["reference"]

        if query in completed_queries:
            print(f"[{i}/{len(samples)}] Skipping already completed: '{query}'")
            continue

        print(f"\n[{i}/{len(samples)}] Query: '{query}'")

        t0 = time.perf_counter()
        output = run_pipeline(query)
        duration = time.perf_counter() - t0

        print((
            f"    Graph done in {duration:.2f}s\n"
            f"    Retries: {output['retries']}\n"
            f"    Internal Eval Score: {output['final_relevance_score']:.2f}"
        ))

        eval_result: Dict[str, Any] = evaluate_sample(
            query=query,
            response=output["answer"],
            contexts=output["contexts"],
            reference=reference
        )

        records.append({
            "query": query,
            "faithfulness": eval_result["faithfulness"],
            "answer_relevancy": eval_result["answer_relevancy"],
            "context_recall": eval_result["context_recall"],
            "context_precision": eval_result["context_precision"],
            "retries": output["retries"],
            "internal_score": output["final_relevance_score"],
            "duration_sec": round(duration, 2),
            "critique": eval_result["critique"],
            "sparse_candidates": output["sparse_hits_in_pool"],
            "raw_candidate_count": output["raw_candidate_count"]
        })

        # Checkpoint immediately to disk after each completed sample
        df = pd.DataFrame(records)
        df.to_csv(output_csv, index=False)
        print(
            f"    [CHECKPOINT] Saved {len(records)}/{len(samples)} results to {output_csv}"
        )

        # Pace AFTER evaluate_sample() so both pipeline + judge calls get a breather
        if i < len(samples):
            time.sleep(4)

    df = pd.DataFrame(records)

    print("\n" + "=" * 50)
    print("CRAG BENCHMARK RESULTS")
    print("=" * 50)

    print(df[
        [
            "query",
            "faithfulness",
            "answer_relevancy",
            "context_recall",
            "context_precision",
            "retries",
            "internal_score",
            "duration_sec",
            "sparse_candidates",
            "raw_candidate_count"
        ]
    ])
    print("-" * 50)
    print("Averages:")
    print(df[
        [
            "faithfulness",
            "answer_relevancy",
            "context_precision",
            "context_recall",
            "duration_sec"
        ]
    ].mean().round(3))
    print("=" * 50)

    # Save to disk
    df.to_csv("benchmark_results.csv", index=False)
    print("Results saved to benchmark_results.csv")

if __name__ == "__main__":
    main()