import psycopg
from psycopg_pool import ConnectionPool
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

DB_URL = "postgresql://postgres:postgres@localhost:5432/zustand_rag"
MODEL_NAME = "BAAI/bge-small-en-v1.5"

print("Loading local embedding model...")
model = SentenceTransformer(MODEL_NAME, local_files_only=True)

# Initialized once; safe across multiple threads.
pool = ConnectionPool(
    conninfo=DB_URL,
    min_size=2,
    max_size=10,
    open=True,
    configure=register_vector # Runs once per physical connection on creation.
)

HYBRID_SEARCH_SQL = """
    WITH semantic_search AS (
        SELECT
            id,
            ROW_NUMBER() OVER (
                ORDER BY embedding <=> %s::vector
            ) AS dense_rank
        FROM zustand_chunks
        ORDER BY embedding <=> %s::vector
        LIMIT %s
    ),
    keyword_search AS (
        SELECT
            id,
            ROW_NUMBER() OVER (
                ORDER BY ts_rank_cd(
                    content_tsv,
                    plainto_tsquery('english', %s),
                    2
                ) DESC
            ) AS sparse_rank
        FROM zustand_chunks
        WHERE content_tsv @@ plainto_tsquery('english', %s)
        ORDER BY ts_rank_cd(
            content_tsv,
            plainto_tsquery('english', %s),
            2
        ) DESC
        LIMIT %s
    )
    SELECT
        c.id,
        c.source_file,
        c.header_hierarchy,
        c.content,
        COALESCE(
            1.0 / (%s + s.dense_rank),
            0.0
        ) +
        COALESCE(
            1.0 / (%s + k.sparse_rank),
            0.0
        ) AS rrf_score,
        s.dense_rank,
        k.sparse_rank
    FROM semantic_search s
    FULL OUTER JOIN keyword_search k ON s.id = k.id
    JOIN zustand_chunks c ON c.id = COALESCE(s.id, k.id)
    ORDER BY rrf_score DESC
    LIMIT %s;
"""

def hybrid_search(query: str, top_k: int = 5, fetch_k: int = 20, rrf_k: int = 60):
    # 1. Embed query locally (normalized to match unit-sphere cosine similarity)
    query_vector = model.encode(
        query,
        normalize_embeddings=True
    ).tolist()

    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                HYBRID_SEARCH_SQL,
                (
                    query_vector, query_vector, fetch_k,    # Semantic Parameters
                    query, query, query, fetch_k,           # Keyword Parameters
                    rrf_k, rrf_k,                           # RRF smoothing params
                    top_k                                   # Final output limit
                )
            )
            rows = cur.fetchall()

    return rows

if __name__ == "__main__":
    # Test query combining conceptual meaning with technical terms.
    test_query = "How to persist state to local storage with middleware"
    print(f"\n--- Running Hybrid Search for: '{test_query}' ---\n")

    results = hybrid_search(test_query, top_k=3)

    for rank, row in enumerate(results, start=1):
        chunk_id, source_file, header, content, rrf_score, dense_rank, sparse_rank = row
        print(f"[{rank}] RRF Score: {rrf_score:.5f} (Dense Rank: {dense_rank}, Sparse Rank: {sparse_rank})")
        print(f"    Source: {source_file} | Header: {header}")
        print(f"    Preview:\n{content.strip()[:200]}...\n")
        print("-" * 70)