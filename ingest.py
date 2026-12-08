import argparse
from collections import Counter
import math
from pathlib import Path

from chunker import chunk_records
from cleaning import clean_text, find_repeated_ngrams
from pdf_loader import SCANNED_TEXT_CHAR_THRESHOLD, _load_pdf_with_stats
import store

DOC_TYPES = ("notes", "textbook", "paper")
BOILERPLATE_NGRAM_N = 6
BOILERPLATE_MIN_PAGE_RATIO = 0.25
EXTRACTABLE_TEXT_WARN_RATIO = 0.50
MAX_VLM_PAGES = 10
EMBED_BATCH_SIZE = 64


def compute_extractable_text_ratio(records: list[dict], total_pages: int) -> tuple[int, float]:
    """Count pages with extractable native text (>= threshold) and return (count, fraction)."""
    if total_pages <= 0:
        return 0, 0.0
    extractable_pages = {
        (r.get("file"), r.get("page"))
        for r in records
        if r.get("type") == "text" and len(r.get("text", "").strip()) >= SCANNED_TEXT_CHAR_THRESHOLD
    }
    count = len(extractable_pages)
    return count, count / total_pages


def detect_boilerplate(records: list[dict], total_pages: int) -> list[tuple[str, int]]:
    """Detect 6-word n-grams appearing on at least 25% of pages (minimum 2 pages)."""
    if total_pages <= 1:
        return []
    min_pages = max(2, math.ceil(BOILERPLATE_MIN_PAGE_RATIO * total_pages))
    return find_repeated_ngrams(
        records,
        n=BOILERPLATE_NGRAM_N,
        min_pages=min_pages,
        top=40,
    )


def load_pdf_records(
    path: str | Path,
    vlm: bool = False,
    max_vlm_pages: int = MAX_VLM_PAGES,
) -> tuple[list[dict], dict[str, int]]:
    """Load PDF records and extraction statistics using cached or live VLM settings."""
    return _load_pdf_with_stats(path, use_vlm=vlm, max_vlm_pages=max_vlm_pages)


def clean_and_chunk_records(
    records: list[dict],
    boilerplate: list[str] | None = None,
    strategy: str = "clean",
) -> list[dict]:
    """Apply explicit/detected boilerplate cleaning and chunk records with the given strategy."""
    bp_list = [p for p in (boilerplate or []) if isinstance(p, str) and p.strip()]
    precleaned: list[dict] = []
    for rec in records:
        rec_copy = dict(rec)
        if rec_copy.get("type") in ("text", "scanned") and bp_list:
            rec_copy["text"] = clean_text(rec_copy["text"], bp_list)
        precleaned.append(rec_copy)
    return chunk_records(precleaned, strategy=strategy)


def upsert_chunks(
    chunks: list[dict],
    doc_type_by_file: dict[str, str],
    collection_name: str,
    embedder=None,
    chroma_client=None,
    progress_cb=None,
) -> int:
    """Embed chunks in batches and upsert into ChromaDB with file and doc_type metadata."""
    if not chunks:
        return 0

    active_embedder = embedder if embedder is not None else store._get_model()
    active_client = chroma_client if chroma_client is not None else store._get_client()

    collection = active_client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
        embedding_function=None,
    )
    total = len(chunks)
    for start in range(0, total, EMBED_BATCH_SIZE):
        batch = chunks[start : start + EMBED_BATCH_SIZE]
        ids = [c["id"] for c in batch]
        docs = [c["text"] for c in batch]
        metadatas = [
            {
                "file": c["file"],
                "page": c["page"],
                "type": c["type"],
                "chunk_index": c["chunk_index"],
                "doc_type": doc_type_by_file.get(c["file"], "notes"),
            }
            for c in batch
        ]
        embeddings = active_embedder.encode(
            docs,
            batch_size=EMBED_BATCH_SIZE,
            normalize_embeddings=True,
        ).tolist()
        collection.upsert(
            ids=ids,
            documents=docs,
            metadatas=metadatas,
            embeddings=embeddings,
        )
        if progress_cb is not None:
            done = min(start + EMBED_BATCH_SIZE, total)
            progress_cb(done, total)
    return total


def ingest_pdf(
    path: str | Path,
    doc_type: str = "notes",
    collection: str = "clean",
    boilerplate: list[str] | None = None,
    auto_boilerplate: bool = False,
    vlm: bool = False,
    max_vlm_pages: int = MAX_VLM_PAGES,
    embedder=None,
    chroma_client=None,
    progress_cb=None,
    preloaded: tuple[list[dict], dict[str, int]] | None = None,
) -> dict:
    """Load, optionally detect/strip boilerplate, chunk (clean), embed, and upsert a PDF."""
    if doc_type not in DOC_TYPES:
        raise ValueError(f"Unknown doc_type {doc_type!r}; expected one of {DOC_TYPES}.")
    if not collection or not str(collection).strip():
        raise ValueError("collection must be a non-empty string.")

    pdf_path = Path(path)
    if preloaded is not None:
        records, stats = preloaded
    else:
        records, stats = load_pdf_records(pdf_path, vlm=vlm, max_vlm_pages=max_vlm_pages)

    total_pages = stats.get("total_pages", 0)
    ext_count, ext_ratio = compute_extractable_text_ratio(records, total_pages)
    detected = detect_boilerplate(records, total_pages)

    active_bp = list(boilerplate) if boilerplate else []
    if auto_boilerplate:
        seen_bp = set(active_bp)
        for gram, _ in detected:
            if gram not in seen_bp:
                seen_bp.add(gram)
                active_bp.append(gram)

    chunks = clean_and_chunk_records(records, boilerplate=active_bp, strategy="clean")
    upsert_chunks(
        chunks,
        doc_type_by_file={pdf_path.name: doc_type},
        collection_name=collection,
        embedder=embedder,
        chroma_client=chroma_client,
        progress_cb=progress_cb,
    )

    type_counts = Counter(c["type"] for c in chunks)
    return {
        "file": pdf_path.name,
        "doc_type": doc_type,
        "collection": collection,
        "total_pages": total_pages,
        "extractable_pages": ext_count,
        "extractable_ratio": round(ext_ratio, 4),
        "low_extractable_warning": ext_ratio < EXTRACTABLE_TEXT_WARN_RATIO,
        "detected_boilerplate": detected,
        "applied_boilerplate": active_bp,
        "total_chunks": len(chunks),
        "chunks_by_type": dict(type_counts),
        "vlm_calls": stats.get("sent_to_vlm", 0) if vlm else 0,
    }


def _print_summary(summary: dict, auto_boilerplate: bool) -> None:
    """Print ingestion summary, chunk counts, and detected boilerplate."""
    print(
        f"Ingested '{summary['file']}' [{summary['doc_type']}] into collection '{summary['collection']}'"
    )
    print(
        f"Pages: {summary['total_pages']} (extractable text: {summary['extractable_pages']}, "
        f"{summary['extractable_ratio']:.1%})"
    )
    if summary["low_extractable_warning"]:
        print("WARNING: Under 50% of pages contain extractable text (consider --vlm).")

    counts = summary["chunks_by_type"]
    print(f"Total chunks: {summary['total_chunks']}")
    for rtype in ("text", "figure", "scanned"):
        print(f"  {rtype}: {counts.get(rtype, 0)}")
    for rtype, cnt in sorted(counts.items()):
        if rtype not in ("text", "figure", "scanned"):
            print(f"  {rtype}: {cnt}")

    detected = summary["detected_boilerplate"]
    status = "applied" if auto_boilerplate else "detected (pass --auto-boilerplate to strip)"
    print(f"Detected boilerplate (6-word n-grams >=25% pages, {status}):")
    if not detected:
        print("  (none)")
    for gram, page_count in detected:
        print(f"  {page_count:>4} pages | {gram}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Load, clean, chunk, and index a PDF into ChromaDB."
    )
    parser.add_argument("pdf_path", help="Path to the PDF file.")
    parser.add_argument(
        "--collection",
        default="clean",
        help="Target ChromaDB collection name (default: clean).",
    )
    parser.add_argument(
        "--doc-type",
        choices=list(DOC_TYPES),
        default="notes",
        help="Document type tag: notes, textbook, or paper (default: notes).",
    )
    parser.add_argument(
        "--auto-boilerplate",
        action="store_true",
        help="Auto-detect and strip 6-word boilerplate n-grams on >=25%% of pages.",
    )
    parser.add_argument(
        "--vlm",
        action="store_true",
        help=f"Enable VLM scanned/figure analysis (capped at {MAX_VLM_PAGES} pages).",
    )
    args = parser.parse_args()

    result = ingest_pdf(
        args.pdf_path,
        doc_type=args.doc_type,
        collection=args.collection,
        auto_boilerplate=args.auto_boilerplate,
        vlm=args.vlm,
    )
    _print_summary(result, auto_boilerplate=args.auto_boilerplate)

