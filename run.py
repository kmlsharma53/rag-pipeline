#!/usr/bin/env python3
"""Interactive REPL for the RAG pipeline."""

from pathlib import Path
from query import get_collection, rag_query

CHROMA_DIR = Path(__file__).resolve().parent / "chroma_db"


def main():
    print("=" * 60)
    print("  RAG Pipeline — Company Document Q&A")
    print("  Type your questions. Type 'quit' to exit.")
    print("=" * 60)

    # Check if ChromaDB has been populated
    if not CHROMA_DIR.exists():
        print("\n  No documents found in ChromaDB!")
        print("  Run 'python ingest.py' first to ingest your documents.\n")
        return

    collection = get_collection()
    doc_count = collection.count()

    if doc_count == 0:
        print("\n  ChromaDB collection is empty!")
        print("  Run 'python ingest.py' first to ingest your documents.\n")
        return

    print(f"\n  Ready! {doc_count} document chunks loaded from ChromaDB.\n")

    while True:
        try:
            question = input("You > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        print()
        answer = rag_query(question, collection)
        print(f"  Answer > {answer}\n")


if __name__ == "__main__":
    main()
