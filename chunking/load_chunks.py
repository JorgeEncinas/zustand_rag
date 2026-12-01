import os
import json
from dotenv import load_dotenv
import psycopg
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

from ingest_docs import ensure_docs_available, parse_and_chunk_docs

load_dotenv() # Loads environment variables from .env file.

DB_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:postgres@localhost:5432/zustand_rag"
)
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5" # 384-dim embedding
BATCH_SIZE = 64

print(f"Loading local embedding model: {EMBEDDING_MODEL}...")
model = SentenceTransformer(EMBEDDING_MODEL)

def insert_chunks():
    ensure_docs_available()
    chunks = parse_and_chunk_docs()
    total = len(chunks)
    print(f"\nPreparing to embed and insert {total} chunks into PostgreSQL...")

    with psycopg.connect(DB_URL) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            # Clear existing data for a clean re-run
            cur.execute("TRUNCATE TABLE zustand_chunks RESTART IDENTITY;")

            for i in range(0, total, BATCH_SIZE):
                batch = chunks[i:i + BATCH_SIZE]
                texts = [
                    #chunk["page_content"] 
                    chunk["expanded_chunk"] # NEW: Changed to the already-processed chunk with the path.
                    for chunk in batch
                ]

                print(f"-- Embedding batch {i + 1} to {min(i+BATCH_SIZE, total)}...")
                # Normalize embeddings so cosine similarity can use
                # the dot product / cosine ops efficiently
                embeddings = model.encode(
                    texts,
                    normalize_embeddings=True,
                    show_progress_bar=False
                )

                rows_to_insert = []
                for chunk, embedding in zip(batch, embeddings):
                    meta = chunk["metadata"]
                    source_file = meta.get("source_file", "")

                    # Seems like we were already doing this, so extract_headers function could be unnecessary?
                    # headers = [v for k, v in sorted(meta.items()) if k.startswith("Header")]
                    # header_hierarchy = " > ".join(headers) if headers else None
                    # -- On the other hand, that means you can already get it from
                    # the processed chunks instead of re-doing it here.
                    header_hierarchy = meta.get("header_hierarchy") or None

                    rows_to_insert.append((
                        source_file,
                        header_hierarchy,
                        # We pass the normal page_content, not the expanded_chunk
                        # because this is what will go into the "content" field,
                        # which is combined by the schema with the header_hierarchy and source_file
                        chunk["page_content"], 
                        json.dumps(meta),
                        embedding.tolist()
                    ))

                cur.executemany(
                    """
                    INSERT INTO zustand_chunks (
                        source_file,
                        header_hierarchy,
                        content,
                        metadata,
                        embedding
                    )
                    VALUES (%s, %s, %s, %s, %s);
                    """,
                    rows_to_insert
                )
                conn.commit()
        print(f"\nFinished! All {total} chunks have been stored in 'zustand_chunks'.")

if __name__ == "__main__":
    insert_chunks()
