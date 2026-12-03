from sentence_transformers import CrossEncoder
from retrieval.search import hybrid_search

from config import RERANKER_MODEL_NAME

print(f"Loading Cross-Encoder model ({RERANKER_MODEL_NAME})...")
reranker = CrossEncoder(RERANKER_MODEL_NAME, local_files_only=True)

def rerank_chunks(query: str, candidates: list, top_n: int = 3):
    """
    candidates: list of rows from hybrid_search:
      (id, source_file, header, content, rrf_score, dense_rank, sparse_rank)
    """
    if not candidates:
        return []

    # 1. Format pairs: [ [query, chunk_content_1], [query, chunk_content_2], ... ]
    # Note we're prepending the source_file, AND the header, to the content.
    pairs = [
        [
            query,
            f"{candidate[1]} | {candidate[2]}\n {candidate[3]}"
            if candidate[2] #Avoid adding "None" when candidate[2] doesn't exist
            else f"{candidate[1]}\n{candidate[3]}"
        ]
        for candidate in candidates
    ]

    # 2. Predict cross-attention logits
    scores = reranker.predict(pairs)

    # 3. Attach re-ranker scores and sort descending
    scored_candidates = []
    for score, candidate in zip(scores, candidates):
        scored_candidates.append({
            "id": candidate[0],
            "source_file": candidate[1],
            "header": candidate[2],
            "content": candidate[3],
            "rrf_score": candidate[4],
            "dense_rank": candidate[5],
            "sparse_rank": candidate[6],
            "rerank_score": float(score)
        })

    scored_candidates.sort(
        key=lambda x: x["rerank_score"],
        reverse=True
    )
    return scored_candidates[:top_n]

if __name__ == "__main__":
    query = "How to persist state to local storage with middleware"
    print(f"\n--- 1. Fetching top 15 candidates via Hybrid Search ---")
    candidates = hybrid_search(query, top_k=15, fetch_k=30)

    print(f"\n--- 2. Re-ranking Candidates with Cross-Encoder ---\n")
    reranked = rerank_chunks(query, candidates, top_n=3)

    for rank, item in enumerate(reranked, start=1):
        print(f"[{rank}] Re-rank Score: {item['rerank_score']:.4f} | RRF Score: {item['rrf_score']:.5f}")
        print(f"    Source: {item['source_file']} | Header: {item['header']}")
        print(f"    Dense Rank: {item['dense_rank']} | Sparse Rank: {item['sparse_rank']}")
        print(f"    Preview:\n{item['content'].strip()[:200]}...\n")
        print("-" * 70)