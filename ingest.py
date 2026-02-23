#!/usr/bin/env python3
"""
Document Ingestion Pipeline
Loads company docs → chunks them → embeds → stores in ChromaDB
"""

import os
from pathlib import Path
import chromadb
from chromadb.utils import embedding_functions

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

DOCS_DIR = Path(__file__).resolve().parent / "docs"
CHROMA_DIR = Path(__file__).resolve().parent / "chroma_db"
COLLECTION_NAME = "company_docs"
CHUNK_SIZE = 500       # characters per chunk
CHUNK_OVERLAP = 50     # overlap between chunks


# ---------------------------------------------------------------------------
# Step 1: Load documents
# ---------------------------------------------------------------------------

def load_documents(docs_dir: Path) -> list[dict]:
    """Read all .txt files from the docs directory."""
    documents = []
    for file_path in sorted(docs_dir.glob("*.txt")):
        text = file_path.read_text(encoding="utf-8")
        documents.append({
            "filename": file_path.name,
            "text": text,
        })
        print(f"  Loaded: {file_path.name} ({len(text)} chars)")
    return documents


# ---------------------------------------------------------------------------
# Step 2: Chunk documents
# ---------------------------------------------------------------------------

def chunk_documents(documents: list[dict], chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[dict]:
    """
    Split documents into smaller chunks for embedding.

    Strategy:
    1. Split by paragraphs (double newline)
    2. Merge small paragraphs together until we hit chunk_size
    3. Overlap between chunks for context continuity
    """
    chunks = []

    for doc in documents:
        paragraphs = [p.strip() for p in doc["text"].split("\n\n") if p.strip()]
        current_chunk = ""
        chunk_index = 0

        for para in paragraphs:
            # If adding this paragraph would exceed chunk_size, save current chunk
            if current_chunk and len(current_chunk) + len(para) + 2 > chunk_size:
                chunks.append({
                    "text": current_chunk.strip(),
                    "filename": doc["filename"],
                    "chunk_index": chunk_index,
                })
                chunk_index += 1
                # Keep the last `overlap` chars for context continuity
                current_chunk = current_chunk[-overlap:] + "\n\n" + para
            else:
                current_chunk = current_chunk + "\n\n" + para if current_chunk else para

        # Don't forget the last chunk
        if current_chunk.strip():
            chunks.append({
                "text": current_chunk.strip(),
                "filename": doc["filename"],
                "chunk_index": chunk_index,
            })

    return chunks


# ---------------------------------------------------------------------------
# Step 3: Store in ChromaDB
# ---------------------------------------------------------------------------

def store_in_chroma(chunks: list[dict]) -> chromadb.Collection:
    """Embed chunks and store them in ChromaDB."""

    # Use sentence-transformers embedding (runs locally, free)
    embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )

    # Create persistent ChromaDB client
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    # Delete existing collection if re-ingesting
    try:
        client.delete_collection(COLLECTION_NAME)
        print("  Cleared existing collection.")
    except Exception:
        pass

    # Create collection with embedding function
    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn,
        metadata={"description": "Company policy documents"},
    )

    # Add chunks to collection
    collection.add(
        ids=[f"{c['filename']}_chunk_{c['chunk_index']}" for c in chunks],
        documents=[c["text"] for c in chunks],
        metadatas=[{"filename": c["filename"], "chunk_index": c["chunk_index"]} for c in chunks],
    )

    return collection


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("  RAG Ingestion Pipeline")
    print("=" * 60)

    # Step 1: Load
    print("\n[1/3] Loading documents...")
    documents = load_documents(DOCS_DIR)
    print(f"  Total: {len(documents)} documents\n")

    # Step 2: Chunk
    print("[2/3] Chunking documents...")
    chunks = chunk_documents(documents)
    print(f"  Total: {len(chunks)} chunks (avg {sum(len(c['text']) for c in chunks) // len(chunks)} chars each)\n")

    # Preview chunks
    for i, chunk in enumerate(chunks[:3]):
        print(f"  --- Chunk {i} ({chunk['filename']}) ---")
        print(f"  {chunk['text'][:100]}...")
        print()

    # Step 3: Embed & Store
    print("[3/3] Embedding and storing in ChromaDB...")
    collection = store_in_chroma(chunks)
    print(f"  Stored {collection.count()} chunks in ChromaDB at: {CHROMA_DIR}\n")

    print("Done! Documents are now searchable.")


if __name__ == "__main__":
    main()
