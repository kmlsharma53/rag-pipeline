#!/usr/bin/env python3
"""
RAG Query Engine
User question → retrieve relevant chunks → augment prompt → generate answer with Claude
"""

import anthropic
import chromadb
from chromadb.utils import embedding_functions
from pathlib import Path

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

CHROMA_DIR = Path(__file__).resolve().parent / "chroma_db"
COLLECTION_NAME = "company_docs"


# ---------------------------------------------------------------------------
# Step 1: Retrieve relevant chunks from ChromaDB
# ---------------------------------------------------------------------------

def get_collection() -> chromadb.Collection:
    """Connect to the existing ChromaDB collection."""
    embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn,
    )


def retrieve(question: str, collection: chromadb.Collection, n_results: int = 3) -> list[dict]:
    """
    Search ChromaDB for the most relevant chunks.

    How it works:
    1. The question is embedded using the same model (all-MiniLM-L6-v2)
    2. ChromaDB finds the top-N chunks with the most similar embeddings
    3. Returns the chunks with their metadata and similarity distances
    """
    results = collection.query(
        query_texts=[question],
        n_results=n_results,
    )

    chunks = []
    for i in range(len(results["documents"][0])):
        chunks.append({
            "text": results["documents"][0][i],
            "filename": results["metadatas"][0][i]["filename"],
            "distance": results["distances"][0][i],
        })
    return chunks


# ---------------------------------------------------------------------------
# Step 2: Build augmented prompt
# ---------------------------------------------------------------------------

def build_prompt(question: str, chunks: list[dict]) -> tuple[str, str]:
    """
    Build the system prompt and user message with retrieved context.

    This is the "Augment" step in RAG — we stuff the retrieved
    documents into the prompt so Claude can answer using them.
    """
    system_prompt = """You are a helpful company HR assistant. Answer questions based ONLY on the provided company documents.

Rules:
1. Only use information from the provided documents to answer.
2. If the documents don't contain enough information to fully answer, say so clearly.
3. Cite which document the information comes from (e.g., "According to the Leave Policy...").
4. Be concise and direct."""

    # Build context from retrieved chunks
    context_parts = []
    for i, chunk in enumerate(chunks, 1):
        source = chunk["filename"].replace("_", " ").replace(".txt", "").title()
        context_parts.append(f"--- Document {i}: {source} ---\n{chunk['text']}")

    context = "\n\n".join(context_parts)

    user_message = f"""Here are the relevant company documents:

{context}

---

Question: {question}"""

    return system_prompt, user_message


# ---------------------------------------------------------------------------
# Step 3: Generate answer with Claude
# ---------------------------------------------------------------------------

def generate(system_prompt: str, user_message: str) -> str:
    """Call Claude API with the augmented prompt."""
    client = anthropic.Anthropic()
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1024,
        system=system_prompt,
        messages=[{"role": "user", "content": user_message}],
    )
    return response.content[0].text


# ---------------------------------------------------------------------------
# Full RAG query pipeline
# ---------------------------------------------------------------------------

def rag_query(question: str, collection: chromadb.Collection, n_results: int = 3, verbose: bool = True) -> str:
    """
    Full RAG pipeline: Retrieve → Augment → Generate

    Args:
        question: User's natural language question
        collection: ChromaDB collection to search
        n_results: Number of chunks to retrieve
        verbose: Print retrieved chunks for transparency
    """
    # Step 1: Retrieve
    chunks = retrieve(question, collection, n_results)

    if verbose:
        print("\n  Retrieved chunks:")
        for i, chunk in enumerate(chunks, 1):
            source = chunk["filename"].replace("_", " ").replace(".txt", "").title()
            print(f"    [{i}] {source} (distance: {chunk['distance']:.4f})")
            print(f"        {chunk['text'][:80]}...")
        print()

    # Step 2: Augment (build prompt with context)
    system_prompt, user_message = build_prompt(question, chunks)

    # Step 3: Generate
    answer = generate(system_prompt, user_message)

    return answer
