import os
import shutil
from pathlib import Path
from git import Repo
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from utils import build_enriched_text, extract_header_hierarchy

REPO_URL = "https://github.com/pmndrs/zustand.git"
REPO_DIR = Path("./repo_zustand")
DOCS_SUBDIR = REPO_DIR / "docs"

def ensure_docs_available():
    """Clones or pulls the latest Zustand documentation files from GitHub."""
    if not REPO_DIR.exists():
        print(f"Cloning repository {REPO_URL}...")
        Repo.clone_from(REPO_URL, REPO_DIR, depth=1)
    else:
        print("Zustand repository already cached locally.")

def parse_and_chunk_docs():
    """ Parses and chunks the Zustand documentation files."""
    headers_to_split_on = [
        ("#", "Header_1"),
        ("##", "Header_2"),
        ("###", "Header_3")
    ]
    markdown_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on,
        strip_headers=False
    )

    # Sub-chunk sections that exceed typical context/embedding limits
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=150,
        separators=[
            "\n```",
            "\n\n",
            "\n",
            " ",
            ""
        ]
    )

    all_chunks = []
    markdown_files = list(
        DOCS_SUBDIR.rglob("*.md")
    )

    if not markdown_files:
        # Fallback to checking root readme
        # if the docs directory structure has changed.
        markdown_files = [
            REPO_DIR / "README.md"
        ]
        print(f"Markdown path has changed to {markdown_files[0]}")

    print(f"Found {len(markdown_files)} markdown files to process in the documentation path.")

    for file_path in markdown_files:
        relative_path = file_path.relative_to(REPO_DIR)
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        header_splits = markdown_splitter.split_text(content)
        final_splits = text_splitter.split_documents(header_splits)

        for split in final_splits:
            header_hierarchy = extract_header_hierarchy(split.metadata)
            chunk_metadata = {
                "source_file": str(relative_path),
                "header_hierarchy": header_hierarchy,
                **split.metadata
            }
            page_content = split.page_content.strip()
            all_chunks.append({
                "expanded_chunk": build_enriched_text(page_content, chunk_metadata),
                "page_content": page_content,
                "metadata": chunk_metadata
            })
            
    return all_chunks

#if __name__ == "__main__":
#    ensure_docs_available()
#    chunks = parse_and_chunk_docs()
#
#    print(f"\nSuccessfully generated {len(chunks)} total chunks.")
#    print("=" * 60)
#    print("PREVIEWING FIRST 3 CHUNKS:")
#    print("=" * 60)
#
#    for i, chunk in enumerate(chunks[:3], start=1):
#        print(f"\n[Chunk {i}]")
#        print(f"Source file: {chunk['metadata'].get('source_file')}")
#        headers = [
#            f"{k}: {v}" for k, v in chunk['metadata'].items() if k.startswith("Header")
#        ]
#        print("-" * 40)
#        print(
#            chunk['page_content'][:350]
#            + ("..." if len(chunk['page_content']) > 350 else "")
#        )
#        print("=" * 60)