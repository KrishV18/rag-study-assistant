import argparse
from collections import defaultdict
from pathlib import Path
import re

from pdf_loader import load_pdf

DEFAULT_BOILERPLATE_PATH = Path(__file__).resolve().parent / "boilerplate.txt"
PUA_RE = re.compile(r"[\ue000-\uf8ff]")


def find_repeated_ngrams(
    records: list[dict],
    n: int = 4,
    min_pages: int = 8,
    top: int = 40,
) -> list[tuple[str, int]]:
    """Find word n-grams appearing on at least min_pages distinct text pages.

    Args:
        records: List of page records returned by load_pdf.
        n: Number of words per n-gram.
        min_pages: Minimum distinct pages an n-gram must appear on.
        top: Maximum number of top n-grams to return.

    Returns:
        List of (ngram, page_count) tuples sorted by descending page count.
    """
    if n <= 0 or top <= 0:
        return []

    ngram_pages: dict[str, set[tuple[str, int]]] = defaultdict(set)

    for record in records:
        if record.get("type", "text") != "text":
            continue
        norm_text = " ".join(record.get("text", "").lower().split())
        words = norm_text.split()
        if len(words) < n:
            continue

        page_key = (record.get("file", ""), int(record.get("page", 0)))
        page_ngrams = {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}
        for gram in page_ngrams:
            ngram_pages[gram].add(page_key)

    frequent = [
        (gram, len(pages))
        for gram, pages in ngram_pages.items()
        if len(pages) >= min_pages
    ]
    frequent.sort(key=lambda item: (-item[1], item[0]))
    return frequent[:top]


def load_boilerplate(path: str | Path = "boilerplate.txt") -> list[str]:
    """Load boilerplate phrases from a text file (one per line, ignoring blanks and # comments)."""
    bp_path = Path(path)
    if not bp_path.is_file() and not bp_path.is_absolute():
        candidate = Path(__file__).resolve().parent / bp_path
        if candidate.is_file():
            bp_path = candidate

    if not bp_path.is_file():
        return []

    phrases: list[str] = []
    for raw_line in bp_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        phrases.append(line)
    return phrases


def clean_text(text: str, boilerplate: list[str]) -> str:
    """Strip U+FFFD, map private-use chars (U+E000-U+F8FF) to bullets, remove boilerplate, collapse spaces."""
    cleaned = text.replace("\ufffd", "")
    cleaned = PUA_RE.sub("•", cleaned)
    # Remove longer phrases first so shorter prefixes don't leave trailing fragments behind.
    ordered = sorted(boilerplate, key=lambda s: len(s.split()), reverse=True)
    for phrase in ordered:
        words = phrase.split()
        if not words:
            continue
        pattern = r"\s+".join(re.escape(word) for word in words)
        cleaned = re.sub(pattern, " ", cleaned, flags=re.IGNORECASE)
    return " ".join(cleaned.split())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Find repeated word n-grams across pages of a PDF to spot boilerplate."
    )
    parser.add_argument("pdf_path", help="Path to the PDF file.")
    parser.add_argument("--n", type=int, default=4, help="Word n-gram length (default: 4).")
    parser.add_argument(
        "--min-pages",
        type=int,
        default=8,
        help="Minimum page appearances required (default: 8).",
    )
    parser.add_argument("--top", type=int, default=40, help="Number of n-grams to print (default: 40).")
    args = parser.parse_args()

    records = load_pdf(args.pdf_path, use_vlm=False)
    ngrams = find_repeated_ngrams(records, n=args.n, min_pages=args.min_pages, top=args.top)
    if not ngrams:
        print("No repeated n-grams found.")
    for gram, count in ngrams:
        print(f"{count:>4} pages | {gram}")

