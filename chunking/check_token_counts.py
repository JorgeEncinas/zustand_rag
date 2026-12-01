import csv
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from transformers import AutoTokenizer

from utils import format_aligned
from ingest_docs import parse_and_chunk_docs

MODEL_NAME = "BAAI/bge-small-en-v1.5"
CHUNKS_PATH = Path("data/processed_chunks.json")

CHUNKS_CSV = Path("benchmarks/tokenizers/bgesmall_chunks.csv")
SUMMARY_CSV = Path("benchmarks/tokenizers/bgesmall_summary.csv")

CSV_FIELDS = [
    "run_timestamp",
    "model_name",
    "max_seq_length",
    "chunk_idx",
    "source_file",
    "header_hierarchy",
    "raw_chars",
    "enriched_chars",
    "raw_tokens",
    "enriched_tokens",
    "exceeds_limit",
]

def append_df_to_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    df.to_csv(path, mode="a", header=write_header, index=False)

def main() -> None:
    chunks = parse_and_chunk_docs()
    run_ts = datetime.now(timezone.utc).isoformat()

    # AutoTokenizer loads ONLY the vocab/tokenizer config;
    # no PyTorch model weights are needed
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    max_seq_length = tokenizer.model_max_length # 512 for BAAI/bge-small-en-v1.5

    records = []
    for idx, chunk in enumerate(chunks):
        raw_text = chunk.get("page_content", "")
        enriched_text = chunk.get("expanded_chunk", "") #build_enriched_text(chunk)
        
        # truncation = False to ENSURE we measure the True, unclipped subword count.
        raw_tokens = len(tokenizer.encode(
            raw_text,
            truncation=False
        ))
        enriched_tokens = len(tokenizer.encode(
            enriched_text,
            truncation=False
        ))

        records.append({
            "run_timestamp": run_ts,
            "model_name": MODEL_NAME,
            "max_seq_length": max_seq_length,
            # TODO: Add chunk size maybe?
            "chunk_idx": idx,
            "source_file": chunk.get("metadata", "").get("source_file", "unknown"),
            "header_hierarchy": chunk.get("metadata", "").get("header_hierarchy", ""),
            "raw_chars": len(raw_text),
            "enriched_chars": len(enriched_text),
            "raw_tokens": raw_tokens,
            "enriched_tokens": enriched_tokens,
            "header_token_overhead": enriched_tokens - raw_tokens,
            "exceeds_limit": enriched_tokens > max_seq_length
        })

    chunk_df = pd.DataFrame(records)
    append_df_to_csv(
        chunk_df,
        CHUNKS_CSV
    )

    over_limit_count = int(chunk_df["exceeds_limit"].sum())
    total_chunks = len(chunk_df)

    summary_df = pd.DataFrame(
        [
            {
                "run_timestamp": run_ts,
                "model_name": MODEL_NAME,
                "vocab_size": tokenizer.vocab_size,
                "max_seq_length": max_seq_length,
                "total_chunks": total_chunks,
                "min_tokens": int(chunk_df["enriched_tokens"].min()),
                "median_tokens": float(chunk_df["enriched_tokens"].median()),
                "mean_tokens": round(float(chunk_df["enriched_tokens"].mean()), 2),
                "p95_tokens": round(float(np.percentile(chunk_df["enriched_tokens"], 95)), 2),
                "max_tokens": int(chunk_df["enriched_tokens"].max()),
                "mean_header_overhead": round(float(chunk_df["header_token_overhead"].mean()), 2),
                "exceeding_count": over_limit_count,
                "exceeding_pct": round((over_limit_count / total_chunks) * 100, 2),
            }
        ]
    )

    append_df_to_csv(summary_df, SUMMARY_CSV)

    # Read back the full summary table so you immediately see all models tested so far
    all_summaries = pd.read_csv(SUMMARY_CSV)
    print(all_summaries.to_string(index=False))

    counts = np.array([
        r["enriched_tokens"]
        for r in records
    ])
    over_limit = [
        r for r in records
        if r["enriched_tokens"] > max_seq_length
    ]

    print(f"Model: {MODEL_NAME} (max_seq_length={max_seq_length})")
    print(format_aligned([
                ("Total chunks", len(records)),
                ("Min tokens", counts.min()),
                ("Median tokens", np.median(counts)),
                ("95th pct", np.percentile(counts, 95)),
                ("Max tokens", counts.max()),
            ],
            gap=20
        )
    )
    print(f"Exceeding {max_seq_length}: {len(over_limit)} / {len(records)}")
    print(f"{float(len(over_limit)) / float(len(records)) * 100.0:.1f}%")

if __name__ == "__main__":
    main()