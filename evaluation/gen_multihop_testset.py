"""Corpus-Driven Multi-Hop Synthetic Dataset Generator.

Generates a balanced benchmark suite containing both single-hop lookups and
multi-hop synthesis queries by pairing semantically related chunks across
distinct source files via pgvector cosine distance.
"""

import os
import json
import random
import psycopg
from typing import List, Tuple, Optional
from pydantic import BaseModel, Field
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage

from dotenv import load_dotenv
load_dotenv()
from utils.net_patch import force_ipv4
force_ipv4()

TEST_FILENAME = "test_multihop_synthetic.json"
api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

class SyntheticSample(BaseModel):
    user_input: str = Field(
        description=(
            "A realistic, self-contained developer question based strictly "
            "on the provided documentation chunk(s)."
        )
    )
    reference: str = Field(
        description=(
            "A concise, factually complete ground-truth answer derived "
            "exclusively from the provided chunk(s)."
        )
    )

def is_transient_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return any(
        k in msg
        for k in ("429", "resource_exhausted", "quota", "timeout", "503", "504", "deadline")
    )

@retry(
    retry=retry_if_exception(is_transient_error),
    stop=stop_after_attempt(5),
    wait=wait_exponential(
        multiplier=2,
        min=4,
        max=20
    ),
    reraise=True
)
def invoke_generator(prompt: List) -> SyntheticSample:
    return llm.invoke(prompt)

def save_checkpoint(dataset: list, output_path: str):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2)

primary_llm = ChatGoogleGenerativeAI(
    model="gemini-3.8-flash",
    api_key=api_key,
    thinking_level="minimal",
    request_timeout=60.0, #Increased from 45.0 seconds.
    max_retries=2,
    #thinking_level="low"
).with_structured_output(
    SyntheticSample,
    method="json_schema"
)

lite_fallback_llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    api_key=api_key,
    thinking_level="minimal",
    request_timeout=60.0,
    max_retries=2,
).with_structured_output(
    SyntheticSample,
    method="json_schema"
)

gen4_fallback_llm = ChatGoogleGenerativeAI(
    model="gemini-4-hydrogen",
    api_key=api_key,
    thinking_level="low",
    request_timeout=60.0,
    max_retries=2,
).with_structured_output(
    SyntheticSample,
    method="json_schema"
)

llm = primary_llm.with_fallbacks(
    [
        lite_fallback_llm,
        gen4_fallback_llm
    ]
)

STYLES = [
    "Ask as a beginner developer using natural, everyday phrasing without mentioning exact API names.",
    "Ask as an experienced TypeScript engineer looking for exact types, signatures, or edge-case behavior.",
    "Ask a direct 'How do I...' implementation question focusing on a specific configuration or integration pattern.",
]

def fetch_paired_chunk(
    cur: psycopg.Cursor,
    seed_id: int,
    seed_embedding: str,
    seed_file: str      
) -> Optional[Tuple[str, str]]:
    """ Finds a semantically related chunk from a DIFFERENT source_file.

    Targets cosine distance in [0.22, 0.50] so the paired chunk shares domain
    concepts without being a near-duplicate paragraph.
    """
    cur.execute(
        """
        SELECT content, source_file 
        FROM zustand_chunks 
        WHERE id != %s 
            AND source_file != %s 
            AND length(content) > 350 
            AND (embedding <=> %s::vector) BETWEEN 0.22 AND 0.50
        ORDER BY random()
        LIMIT 1;
        """,
        (seed_id, seed_file, seed_embedding),
    )
    row = cur.fetchone()
    if row:
        return row[0], row[1]

    # FALLBACK: take the nearest cross-file neighbor
    # if not one result fell inside [0.22, 0.50]
    print("[WARN] Looking for a fallback...")
    cur.execute(
        """
        SELECT content, source_file 
        FROM zustand_chunks 
        WHERE id != %s 
            AND source_file != %s 
            AND length(content) > 350 
        ORDER BY embedding <=> %s::vector ASC
        LIMIT 1;
        """,
        (seed_id, seed_file, seed_embedding)
    )
    fallback = cur.fetchone()
    return (fallback[0], fallback[1]) if fallback else None

def generate_multihop_testset(
    db_dsn: str,
    num_single_hop: int = 6,
    num_multi_hop: int = 6,
    output_path: str = f"tests/{TEST_FILENAME}"
):
    total_seeds = num_single_hop + num_multi_hop

    with psycopg.connect(db_dsn) as conn:
        with conn.cursor() as cur:
            # 1. Sample substantive seed chunks
            # (cast embedding to text for safe transport)
            cur.execute(
                """
                SELECT id, content, source_file, embedding::text
                FROM zustand_chunks
                WHERE length(content) > 350
                ORDER BY random()
                LIMIT %s;
                """,
                (total_seeds,) #Needs the trailing comma to construct a tuple.
            )
            seed_rows = cur.fetchall()

            dataset = []

            # 2. Generate Single-Hop Samples
            print(f"--- Generating {num_single_hop} Single-Hop Samples ---")
            for idx, (_, content, source_file, _) in enumerate(seed_rows[:num_single_hop], start=1):
                style_instruction = random.choice(STYLES)
                prompt = [
                    SystemMessage(
                        content=(
                            "You are a benchmark dataset generator for a Zustand documentation RAG system.\n"
                            f"Persona/Style: {style_instruction}\n"
                            "Generate a self-contained developer question and a concise ground-truth reference answer "
                            "using ONLY the provided text. Never mention 'the text', 'the snippet', or 'the chunk'."
                        )
                    ),
                    HumanMessage(
                        content=f"Source File: {source_file}\n\nDocumentation Chunk:\n{content}"
                    ),
                ]
                sample = invoke_generator(prompt)
                dataset.append({
                    "user_input": sample.user_input,
                    "reference": sample.reference
                })
                save_checkpoint(dataset, output_path)
                print(f"[Single {idx}/{num_single_hop}] {sample.user_input}")

            # 3. Generate Multi-Hop Cross-Document Samples
            print(f"\n--- Generating {num_multi_hop} Multi-Hop Samples ---")
            for idx, (seed_id, content_a, file_a, emb_a) in enumerate(
                seed_rows[num_single_hop:], start=1
            ):
                paired = fetch_paired_chunk(
                    cur,
                    seed_id,
                    emb_a,
                    file_a
                )
                if not paired:
                    continue

                content_b, file_b = paired
                style_instruction = random.choice(STYLES)
                prompt = [
                    SystemMessage(
                        content=(
                            "You are a senior benchmark designer creating multi-hop evaluation queries for a "
                            "Zustand documentation RAG system.\n"
                            f"Persona/Style: {style_instruction}\n\n"
                            "Rules:\n"
                            "1. Write ONE realistic, self-contained developer question that requires combining "
                            "concepts, APIs, or patterns from BOTH Document A and Document B.\n"
                            "2. Neither document alone should be sufficient to give the full answer.\n"
                            "3. Synthesize a concise, factually complete ground-truth reference answer from both chunks.\n"
                            "4. Never refer to 'Document A', 'Document B', or 'the provided snippets'."
                        )
                    ),
                    HumanMessage(
                        content=(
                            f"Document A ({file_a}):\n{content_a}\n\n"
                            f"---\n\n"
                            f"Document B ({file_b}):\n{content_b}"
                        )
                    ),
                ]
                sample = invoke_generator(prompt)
                dataset.append({
                    "user_input": sample.user_input,
                    "reference": sample.reference
                })
                save_checkpoint(dataset, output_path)
                print(f"[Multi {idx}/{num_multi_hop}] ({file_a} + {file_b})\n    Q: {sample.user_input}")

    # 4. Append negative / out-of-scope guardrail cases
    dataset.extend([
        {
            "user_input": "How do I configure Redux Toolkit slice reducers with configureStore?",
            "reference": "Out of scope for Zustand. Zustand does not use Redux Toolkit or configureStore.",
        },
        {
            "user_input": "How do I set up Vuex mutations and getters in a Vue 3 app?",
            "reference": "Out of scope for Zustand. Zustand is a state management library for React/vanilla JS, not Vuex.",
        },
    ])

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2)

    print(f"\nSaved {len(dataset)} total test cases to {output_path}")

if __name__ == "__main__":
    DB_DSN = os.environ["DATABASE_URL"]
    generate_multihop_testset(
        DB_DSN,
        num_single_hop=6,
        num_multi_hop=6
    )