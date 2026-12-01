CREATE EXTENSION IF NOT EXISTS vector;

DROP TABLE IF EXISTS zustand_chunks;

CREATE TABLE IF NOT EXISTS zustand_chunks (
    id SERIAL PRIMARY KEY,
    source_file TEXT NOT NULL,
    header_hierarchy TEXT,
    content TEXT NOT NULL,
    metadata JSONB DEFAULT '{}'::jsonb,
    embedding vector(384), /* 1536-dim for OpenAI, 384 for sentence-transformers BAAI/bge-small-en-v1.5 */ /* For code, include header and source file in the embedding! */
    content_tsv tsvector GENERATED ALWAYS AS (
        setweight(
            to_tsvector(
                'english',
                coalesce(header_hierarchy, '') || ' ' ||
                regexp_replace(coalesce(source_file, ''), '[-_/.]+', ' ', 'g') /* Remove these characters to ensure we get separate searchable lexemes.*/
            ),
            'A' /* We try to add the header here with higher priority weight since it can indicate what this chunk is about */
        ) ||
        setweight(to_tsvector('english', coalesce(content, '')), 'B') /* And a slightly lower priority to the chunk itself (sparse representation only!) */
    ) STORED
);

CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
ON zustand_chunks
USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS idx_chunks_content_tsv
ON zustand_chunks
USING gin (content_tsv);