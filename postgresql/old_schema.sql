CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS zustand_chunks (
    id SERIAL PRIMARY KEY,
    source_file TEXT NOT NULL,
    header_hierarchy TEXT,
    content TEXT NOT NULL,
    metadata JSONB DEFAULT '{}'::jsonb,
    embedding vector(384), /* 1536-dim for OpenAI, 384 for sentence-transformers */
    content_tsv tsvector GENERATED ALWAYS AS (
        to_tsvector('english', content)
    ) STORED
);

CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
ON zustand_chunks
USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS idx_chunks_content_tsv
ON zustand_chunks
USING gin (content_tsv);