import argparse
from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer

from chunker import chunk_records
from pdf_loader import load_pdf

CHROMA_PATH = Path(__file__).resolve().parent / ".chroma"
MODEL_NAME = "BAAI/bge-small-en-v1.5"
BATCH_SIZE = 64
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

_client = None
_model = None


def _get_client() -> chromadb.ClientAPI:
    """Create and reuse the persistent ChromaDB client."""
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    return _client


def _get_model() -> SentenceTransformer:
    """Load and reuse the sentence-transformer embedding model lazily."""
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def build_index(chunks: list[dict], collection_name: str) -> None:
    """Embed chunk texts in batches of 64 and upsert them into ChromaDB.

    Args:
        chunks: Chunk dicts produced by chunk_records.
        collection_name: Target ChromaDB collection name.
    """
    if not chunks:
        print("No chunks to index.")
        return

    client = _get_client()
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
        embedding_function=None,
    )
    model = _get_model()

    total = len(chunks)
    for start in range(0, total, BATCH_SIZE):
        batch = chunks[start : start + BATCH_SIZE]
        ids = [c["id"] for c in batch]
        documents = [c["text"] for c in batch]
        metadatas = [
            {
                "file": c["file"],
                "page": c["page"],
                "type": c["type"],
                "chunk_index": c["chunk_index"],
            }
            for c in batch
        ]
        embeddings = model.encode(
            documents,
            batch_size=BATCH_SIZE,
            normalize_embeddings=True,
        ).tolist()

        collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings,
        )
        print(f"Indexed {min(start + BATCH_SIZE, total)}/{total} chunks into '{collection_name}'.")


def search(query: str, collection_name: str, k: int = 5) -> list[dict]:
    """Query a ChromaDB collection using BGE query prefixing and return scored results.

    Args:
        query: Search query string.
        collection_name: Name of the ChromaDB collection to query.
        k: Maximum number of results to return.

    Returns:
        List of dicts {"id", "text", "file", "page", "type", "score"}, sorted best first.
    """
    if k <= 0:
        return []

    client = _get_client()
    collection = client.get_collection(name=collection_name, embedding_function=None)
    count = collection.count()
    if count == 0:
        return []

    model = _get_model()
    prefixed_query = f"{QUERY_PREFIX}{query}"
    query_embedding = model.encode([prefixed_query], normalize_embeddings=True)[0].tolist()

    raw = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(k, count),
        include=["documents", "metadatas", "distances"],
    )

    ids = raw["ids"][0]
    documents = raw["documents"][0]
    metadatas = raw["metadatas"][0]
    distances = raw["distances"][0]

    results = [
        {
            "id": item_id,
            "text": doc_text,
            "file": meta["file"],
            "page": meta["page"],
            "type": meta["type"],
            "score": 1.0 - float(dist),
        }
        for item_id, doc_text, meta, dist in zip(ids, documents, metadatas, distances)
    ]
    results.sort(key=lambda item: item["score"], reverse=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Build and query a persistent ChromaDB vector index for study PDFs."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_parser = subparsers.add_parser("build", help="Load, chunk, and index a PDF.")
    build_parser.add_argument("pdf_path", help="Path to the PDF file.")
    build_parser.add_argument(
        "collection_name",
        nargs="?",
        default="naive",
        help="ChromaDB collection name (default: naive).",
    )
    build_parser.add_argument(
        "--strategy",
        choices=["fixed", "clean", "clean_sentence"],
        default="fixed",
        help="Chunking strategy to use (default: fixed).",
    )

    search_parser = subparsers.add_parser("search", help="Search an existing ChromaDB collection.")
    search_parser.add_argument("query", help="Search query text.")
    search_parser.add_argument(
        "collection_name",
        nargs="?",
        default="naive",
        help="ChromaDB collection name (default: naive).",
    )
    search_parser.add_argument(
        "k",
        nargs="?",
        type=int,
        default=5,
        help="Number of top results to return (default: 5).",
    )

    args = parser.parse_args()

    if args.command == "build":
        records = load_pdf(args.pdf_path, use_vlm=True, max_vlm_pages=0)
        chunks = chunk_records(records, strategy=args.strategy)
        build_index(chunks, args.collection_name)
    elif args.command == "search":
        hits = search(args.query, args.collection_name, k=args.k)
        if not hits:
            print("No results found.")
        for rank, hit in enumerate(hits, start=1):
            print(f"{rank}. score={hit['score']:.4f} | id={hit['id']}")
            print(f"   {hit['text'][:200]}")

