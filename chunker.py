import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re

from cleaning import clean_text, load_boilerplate
from pdf_loader import load_pdf

MIN_CHUNK_CHARS = 50
VALID_STRATEGIES = ("fixed", "clean", "clean_sentence")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9•●▪◦◆◇►▸➢\-*])")


def _split_fixed(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into word-aligned windows of up to chunk_size with character overlap."""
    n = len(text)
    if n < MIN_CHUNK_CHARS:
        return []
    if n <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0

    while start < n:
        raw_end = min(start + chunk_size, n)
        cut = raw_end

        if raw_end < n:
            while cut > start and not text[cut].isspace():
                cut -= 1
            # If no whitespace exists inside [start, raw_end], cut at raw_end to guarantee progress.
            if cut == start:
                cut = raw_end

        chunk_text = text[start:cut].strip()
        if len(chunk_text) >= MIN_CHUNK_CHARS:
            chunks.append(chunk_text)

        if cut >= n:
            break

        next_start = cut - overlap
        if next_start <= start:
            next_start = cut
        elif text[next_start].isspace():
            while next_start < cut and text[next_start].isspace():
                next_start += 1
        elif not text[next_start - 1].isspace():
            # Align overlap start to a word boundary without moving backward past `start`.
            word_start = next_start
            while word_start > start and not text[word_start - 1].isspace():
                word_start -= 1
            if word_start > start:
                next_start = word_start
            else:
                while next_start < cut and not text[next_start].isspace():
                    next_start += 1

        while next_start < n and text[next_start].isspace():
            next_start += 1
        if next_start <= start:
            next_start = cut

        start = next_start

    return chunks


def _carry_sentence_overlap(
    current_sentences: list[str],
    next_sentence_len: int,
    chunk_size: int,
    overlap: int,
) -> list[str]:
    """Select trailing sentences totaling <= overlap chars that still allow next_sentence to fit."""
    carried: list[str] = []
    carried_len = 0
    for sent in reversed(current_sentences):
        added = len(sent) if not carried else len(sent) + 1
        if carried_len + added <= overlap:
            carried.append(sent)
            carried_len += added
        else:
            break
    carried.reverse()

    # Ensure forward progress: never repeat the entire current chunk or block the next sentence.
    while carried and (
        len(carried) == len(current_sentences)
        or len(" ".join(carried)) + 1 + next_sentence_len > chunk_size
    ):
        carried.pop(0)
    return carried


def _split_sentences(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into sentences and greedily pack whole sentences up to chunk_size with overlap."""
    sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(text) if s.strip()]
    if not sentences:
        return []

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    i = 0

    while i < len(sentences):
        sent = sentences[i]

        if len(sent) > chunk_size:
            if current:
                joined = " ".join(current)
                if len(joined) >= MIN_CHUNK_CHARS:
                    chunks.append(joined)
                current = []
                current_len = 0
            chunks.extend(_split_fixed(sent, chunk_size=chunk_size, overlap=overlap))
            i += 1
            continue

        candidate_len = len(sent) if not current else current_len + 1 + len(sent)
        if candidate_len <= chunk_size:
            current.append(sent)
            current_len = candidate_len
            i += 1
            continue

        joined = " ".join(current)
        if len(joined) >= MIN_CHUNK_CHARS:
            chunks.append(joined)

        current = _carry_sentence_overlap(current, len(sent), chunk_size, overlap)
        current_len = len(" ".join(current)) if current else 0

    if current:
        joined = " ".join(current)
        if len(joined) >= MIN_CHUNK_CHARS:
            chunks.append(joined)

    return chunks


def chunk_records(
    records: list[dict],
    chunk_size: int = 800,
    overlap: int = 150,
    strategy: str = "fixed",
) -> list[dict]:
    """Split load_pdf records into chunk dicts suitable for embedding and indexing.

    Args:
        records: List of page/figure records produced by load_pdf.
        chunk_size: Maximum character length per window for splitting.
        overlap: Target character overlap between consecutive chunks within a record.
        strategy: "fixed", "clean", or "clean_sentence".

    Returns:
        List of chunk dicts with keys: "id", "file", "page", "type", "chunk_index", "text".
    """
    if strategy not in VALID_STRATEGIES:
        raise ValueError(f"Unknown chunking strategy: {strategy!r}")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size.")

    boilerplate = load_boilerplate() if strategy in ("clean", "clean_sentence") else []
    chunks: list[dict] = []
    # Track chunk_index per (file, page, type) so IDs remain unique and contiguous.
    index_counters: dict[tuple[str, int, str], int] = defaultdict(int)

    for record in records:
        file_name = record["file"]
        page_num = record["page"]
        record_type = record["type"]
        text = record.get("text", "").strip()

        if record_type == "figure":
            if len(text) < MIN_CHUNK_CHARS:
                continue
            pieces = [text]
        else:
            if strategy in ("clean", "clean_sentence"):
                text = clean_text(text, boilerplate)
            if len(text) < MIN_CHUNK_CHARS:
                continue
            if strategy == "clean_sentence":
                pieces = _split_sentences(text, chunk_size=chunk_size, overlap=overlap)
            else:
                pieces = _split_fixed(text, chunk_size=chunk_size, overlap=overlap)

        counter_key = (file_name, page_num, record_type)
        for piece in pieces:
            if len(piece) < MIN_CHUNK_CHARS:
                continue
            chunk_idx = index_counters[counter_key]
            index_counters[counter_key] += 1
            chunks.append(
                {
                    "id": f"{file_name}::p{page_num}::{record_type}::{chunk_idx}",
                    "file": file_name,
                    "page": page_num,
                    "type": record_type,
                    "chunk_index": chunk_idx,
                    "text": piece,
                }
            )

    return chunks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Load a PDF (using cached VLM outputs only), chunk it, and print stats."
    )
    parser.add_argument("pdf_path", help="Path to the PDF file.")
    parser.add_argument("--chunk-size", type=int, default=800, help="Chunk window size (default: 800).")
    parser.add_argument("--overlap", type=int, default=150, help="Window overlap in chars (default: 150).")
    parser.add_argument(
        "--strategy",
        choices=list(VALID_STRATEGIES),
        default="fixed",
        help="Chunking strategy (default: fixed).",
    )
    args = parser.parse_args()

    pdf_path = Path(args.pdf_path)
    records = load_pdf(pdf_path, use_vlm=True, max_vlm_pages=0)
    chunks = chunk_records(
        records,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        strategy=args.strategy,
    )

    type_counts = Counter(c["type"] for c in chunks)
    print(f"Total chunks: {len(chunks)}")
    print("Chunks per type:")
    for rtype in ("text", "figure", "scanned"):
        print(f"  {rtype}: {type_counts.get(rtype, 0)}")
    for rtype, count in sorted(type_counts.items()):
        if rtype not in ("text", "figure", "scanned"):
            print(f"  {rtype}: {count}")

    if not chunks:
        print("Average chunk length: 0.0")
        print("Min chunk length: 0")
        print("Max chunk length: 0")
    else:
        lengths = [len(c["text"]) for c in chunks]
        print(f"Average chunk length: {sum(lengths) / len(lengths):.1f}")
        print(f"Min chunk length: {min(lengths)}")
        print("Max chunk length:", max(lengths))

        samples = [
            ("First", chunks[0]),
            ("Middle", chunks[len(chunks) // 2]),
            ("Last", chunks[-1]),
        ]
        for label, chunk in samples:
            print(f"\n--- {label} sample [{chunk['id']}] (len={len(chunk['text'])}) ---")
            print(chunk["text"])
