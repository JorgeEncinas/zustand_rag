# Corrective RAG for Zustand Documentation

Hi! This is a RAG system I elaborated for didactic purposes; I wanted to understand RAG systems better by building one from top to bottom. This system concerns the Zustand Documentation, so that users may query and better understand said library. Thank you to the Zustand developers for their wonderful work.

# System Description

This is a Corrective, Hybrid Retrieval-Augmented Generation (CRAG) system that implements Dense Semantic and Sparse Lexical Search, joining them through Reciprocal Rank Fusion (RRF) and then followed by Cross-Encoder reranking and self-correcting query refinement.

Key features:
- **Intent Guardrail:** Clarifies intent before performing expensive queries
- **Dual-Query Formulation:** Creates a special query for Lexical Search to prevent strict AND queries.
- **Self-correcting Retrieval Loop:** Evaluates retrieved chunks and can rewrite the queries if necessary to retrieve better results

# Tech Stack

- **Docker:** Holds the PostgreSQL instance.
- **PostgreSQL (`pgvector` + Full-Text Search):** Stores Zustand documentation chunks with context-enriched metadata (`source_file` and section `header`).
  - `embedding` (`pgvector` with HNSW index): Dense embeddings via `BAAI/bge-small-en-v1.5`.
  - `content_tsv` (`tsvector` with GIN index): Weighted sparse vectors prioritizing source file paths and section headers (`'A'`) over body content (`'B'`).
- **Reranking:** `BAAI/bge-reranker-base` Cross-Encoder scoring fused RRF candidates.
- **LangGraph & Gemini API:** Stateful cyclic workflow orchestrating routing, retrieval, relevance grading, query rewriting, and cited answer generation with structured outputs (`Pydantic`).
- **FastAPI:** Exposes the pipeline via a typed REST endpoint (`/api/chat`).

# System Evaluation

To evaluate the system, there's a Corpus-Driven Multi-Hop Synthetic Dataset Generator under `evaluation/gen_multihop_testset.py` which was used to create up to 12 different test queries.

There are 2 additional test queries being used as non-relevant queries, testing if the system indeed indicates these queries are beyond its scope. The total number of tests is thus 14.

We evaluate five metrics:
- Faithfulness
- Answer Relevancy
- Context Precision
- Context Recall
- Duration (seconds)

While `Duration (seconds)` concerns the time the tests take, the rest are evaluated through `LLM-as-a-judge`. This can be observed under `evaluation/evaluate_ragas.py`.

# Findings

A more detailed post-mortem is in the works, but in short:

1. **Chunk representation matters most:** Embedding source file paths and section headers alongside chunk content (and weighting them `'A'` in PostgreSQL `tsvector`) delivered the largest jump in retrieval quality.
2. **Lexical search requires stripped-down `AND` queries:** Raw conversational prompts fail implicit `AND` matching in PostgreSQL `websearch_to_tsquery`, while naive `OR` queries flood Reciprocal Rank Fusion with noisy matches. Stripping queries down to 2–3 core technical terms balances precision and recall.
3. **Widening the pre-reranker pool (`top_k=25`) and keeping `TOP_N_CHUNKS=4` improved recall:** Giving `bge-reranker-base` a wider RRF candidate pool prevented sparse hits from evicting valid dense matches prematurely, and keeping 4 post-rerank chunks recovered multi-chunk answers with minimal impact on context precision.

### Averages
As of the last of my tests, here are the results:

- faithfulness          1.000
- answer_relevancy      0.821
- context_precision     0.726
- context_recall        0.893
- duration_sec         12.456