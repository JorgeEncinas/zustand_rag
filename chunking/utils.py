#def build_enriched_text(chunk: dict) -> str:
#    metadata = chunk.get("metadata", {})
#    clean_source = (
#        metadata.get("source_file", "")
#        .replace(".md", "")
#        .replace(".mdx", "")
#        .replace("-", " ")
#        .replace("_", " ")
#        .strip()
#    )
#    hierarchy = metadata.get("header_hierarchy", "").strip()

#    prefix_parts = [p for p in (clean_source, hierarchy) if p]
#    if not prefix_parts:
#        return chunk["page_content"]
#
#    return f"Context: {' | '.join(prefix_parts)}\n\n{chunk['page_content']}"

def build_enriched_text(chunk_page_content, chunk_metadata) -> str:
    """ Add in the document's source file and header to the chunk itself,
        so that both Semantic and Sparse searching may benefit from these
        terms when the chunk originally is code only, which would lack
        important context.
    """
    # e.g. "docs/guides/typescript.md" -> "guides / typescript"
    clean_source = (
        chunk_metadata.get("source_file", "")
        .replace(".md", "")
        .replace(".mdx", "")
        .replace("-", " ")
        .replace("_", " ")
        .strip()
    )
    hierarchy = (chunk_metadata.get("header_hierarchy") or "").strip()

    prefix_parts = [p for p in (clean_source, hierarchy) if p]
    if not prefix_parts:
        return chunk_page_content

    header_banner = " | ".join(prefix_parts)
    return f"Context: {header_banner}\n\n{chunk_page_content}"

def format_aligned(rows: list[tuple[str, object]], gap: int = 4) -> str:
    """Utility for printing stats, ensuring we get all entries aligned vertically."""
    max_len = max(len(label) for label, _ in rows)
    return "\n".join(
        f"{label:<{max_len + gap}}{val}" for label, val in rows
    )

def extract_header_hierarchy(meta: dict) -> str | None:
    headers= [
        v.strip() for k, v in sorted(meta.items())
        if k.startswith("Header") and v.strip()
    ]
    return " > ".join(headers) if headers else None