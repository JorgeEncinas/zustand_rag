""" Corpus-Driven Synthetic Dataset Generation
    Standard practice for benchmarking RAG systems on unfamiliar or large
    repositories.
    Sample existing chunks directly from your PostgreSQL DB and let the
    LLM generate realistic user queries and ground-truth references from them.
    By pulling random rows from your database, and applying Style Constraints
    (e.g., colloquial, TypeScript-specific, or conceptual),
    you can generate 15-20 high-variance test cases in seconds!
"""

import os
import json
import random
import psycopg
from typing import List
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage

from dotenv import load_dotenv
load_dotenv()
from utils.net_patch import force_ipv4
force_ipv4()
api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

TEST_FILENAME = "test_multihop_synthetic.json"

class SyntheticSample(BaseModel):
    user_input: str = Field(
        description=(
            "A realistic developer question based strictly "
            "on the provided documentation chunk."
        )
    )
    reference: str = Field(
        description=(
            "A concise, factually complete ground-truth "
            "answer derived exclusively from the chunk."
        )
    )

def invoke_generator(prompt: List) -> SyntheticSample:
    return llm.invoke(prompt)

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash",
    api_key=api_key,
).with_structured_output(
    SyntheticSample,
    method="json_schema"
)

STYLES = [
    "Ask as a beginner developer using natural, everyday phrasing without mentioning exact API names.",
    "Ask as an experienced TypeScript engineer looking for exact types, signatures, or edge-case behavior.",
    "Ask a direct 'How do I...' implementation question focusing on a specific configuration option.",
]

def generate_synthetic_testset(
        db_dsn: str,
        num_samples: int = 12,
        output_path: str = f"tests/{TEST_FILENAME}",
):
    # 1. Sample substantive chunks from PostgreSQL
    #    (skip tiny header-only chunks)
    with psycopg.connect(db_dsn) as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT content, source_file
                FROM document_chunks
                WHERE length(content) > 350
                ORDER BY random()
                LIMIT %s;
            """, (num_samples,)
            )
            rows = cur.fetchall()

    dataset = []
    for idx, (content, source_file) in enumerate(rows):
        style_instruction = random.choice(STYLES)
        prompt = [
            SystemMessage(
                content=(
                    "You are a benchmark dataset generator for a Zustand documentation RAG system.\n"
                    f"Instruction: {style_instruction}\n"
                    "Generate a self-contained developer question and a concise ground-truth reference answer "
                    "using ONLY the provided text. Do not reference 'the text' or 'the snippet' in the question."
                )
            ),
            HumanMessage(content=f"Source File: {source_file}\n\nDocumentation Chunk:\n{content}"),
        ]

        sample: SyntheticSample = llm.invoke(prompt)
        dataset.append({
            "user_input": sample.user_input,
            "reference": sample.reference
        })
        print(f"[{idx + 1}/{len(rows)}] Generated: {sample.user_input}")

    # 2. Append 1 or 2 out-of-scope negative test cases to verify guardrails.
    dataset.append({
        "user_input": "How do I configure Redux Toolkit slice reducers with configureStore?",
        "reference": "Out of scope for Zustand. Zustand does not use Redux Toolkit or configureStore."
    })

    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True
    )
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2)

    print(f"\nSaved {len(dataset)} test cases to {output_path}")

if __name__ == "__main__":
    DB_DSN = os.environ["DATABASE_URL"] # Adjust to your Postgres connection string
    generate_synthetic_testset(DB_DSN, num_samples=12)