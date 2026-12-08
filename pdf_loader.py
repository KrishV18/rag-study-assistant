import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import pymupdf

from vlm import describe_image

SCANNED_TEXT_CHAR_THRESHOLD = 50
MIN_IMAGE_RECT_AREA_RATIO = 0.05
MIN_IMAGE_PIXEL_DIM = 150
MAX_IMAGE_REPEAT_PAGES = 3
MAX_IMAGE_REPEAT_RATIO = 0.20
HEADER_FOOTER_BAND_RATIO = 0.10
MIN_VECTOR_DRAWING_ITEMS = 30
MIN_VECTOR_BBOX_AREA_RATIO = 0.08
CROP_PADDING_PX = 10
RENDER_DPI = 150
CACHE_DIR = Path(__file__).resolve().parent / ".cache" / "vlm"

SCANNED_PROMPT = (
    "Transcribe all readable text on this scanned page accurately, preserving "
    "headings, lists, tables, and formulas in clean plain text. Output only the transcribed text."
)
FIGURE_PROMPT = (
    "Inspect this cropped image from a study document and respond with JSON ONLY "
    "(no markdown fences, no commentary) matching this exact schema:\n"
    '{"relevant": bool, "diagram_type": "flowchart|block_diagram|state_diagram|'
    'memory_layout|graph_or_chart|table|other", "title": str, "description": str, "labels": [str]}\n\n'
    "Relevance rules:\n"
    "- Set relevant=false for logos, institution emblems, decorative banners or headers, "
    "backgrounds, photos of people, borders, icons, or watermarks.\n"
    "- Set relevant=true ONLY for technical diagrams, charts, tables-as-images, or figures "
    "that explain a concept useful for exam questions.\n"
    "When relevant=true, extract an informative title, a clear description of the concept and "
    "visual structure, and all visible labels/text in labels. When relevant=false, return empty "
    "strings and an empty labels list."
)


def _file_sha256(path: Path) -> str:
    """Compute the SHA-256 hex digest of a file in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _collect_repeated_image_xrefs(doc: pymupdf.Document) -> set[int]:
    """Return image xrefs whose bytes appear on 3+ pages or >20% of document pages."""
    total_pages = len(doc)
    xref_to_hash: dict[int, str] = {}
    hash_to_pages: dict[str, set[int]] = defaultdict(set)

    for page_idx, page in enumerate(doc):
        for img in page.get_images(full=True):
            xref = img[0]
            if xref <= 0:
                continue
            if xref not in xref_to_hash:
                extracted = doc.extract_image(xref)
                raw_bytes = extracted.get("image") if extracted else None
                if not raw_bytes:
                    continue
                xref_to_hash[xref] = hashlib.sha256(raw_bytes).hexdigest()
            hash_to_pages[xref_to_hash[xref]].add(page_idx)

    repeated_hashes = {
        img_hash
        for img_hash, pages in hash_to_pages.items()
        # Require >= 2 pages for the ratio rule so short (1-4 page) PDFs keep unique figures.
        if len(pages) >= MAX_IMAGE_REPEAT_PAGES
        or (len(pages) >= 2 and len(pages) > MAX_IMAGE_REPEAT_RATIO * total_pages)
    }
    return {xref for xref, img_hash in xref_to_hash.items() if img_hash in repeated_hashes}


def _in_header_or_footer(rect: pymupdf.Rect, page_rect: pymupdf.Rect) -> bool:
    """Return True if rect lies completely inside the top 10% or bottom 10% band."""
    top_band = page_rect.y0 + HEADER_FOOTER_BAND_RATIO * page_rect.height
    bottom_band = page_rect.y1 - HEADER_FOOTER_BAND_RATIO * page_rect.height
    return rect.y1 <= top_band or rect.y0 >= bottom_band


def _union_rects(rects: list[pymupdf.Rect]) -> pymupdf.Rect:
    """Compute the union bounding box across rects, including zero-width/height lines."""
    return pymupdf.Rect(
        min(r.x0 for r in rects),
        min(r.y0 for r in rects),
        max(r.x1 for r in rects),
        max(r.y1 for r in rects),
    )


def _find_figure_bbox(page: pymupdf.Page, repeated_xrefs: set[int]) -> pymupdf.Rect | None:
    """Return union bounding box of surviving raster/vector figures, or None if filtered out."""
    page_rect = page.rect
    page_area = page_rect.width * page_rect.height
    if page_area <= 0:
        return None

    surviving_rects: list[pymupdf.Rect] = []

    for img in page.get_images(full=True):
        xref, img_width, img_height = img[0], img[2], img[3]
        if xref in repeated_xrefs:
            continue
        if img_width < MIN_IMAGE_PIXEL_DIM or img_height < MIN_IMAGE_PIXEL_DIM:
            continue
        for raw_rect in page.get_image_rects(xref):
            rect = raw_rect & page_rect
            if rect.is_empty:
                continue
            if (rect.width * rect.height) < MIN_IMAGE_RECT_AREA_RATIO * page_area:
                continue
            if _in_header_or_footer(rect, page_rect):
                continue
            surviving_rects.append(rect)

    drawing_rects: list[pymupdf.Rect] = []
    for drawing in page.get_drawings():
        raw_rect = drawing.get("rect")
        if raw_rect is None or not raw_rect.is_valid or raw_rect.is_infinite:
            continue
        # Clamp manually instead of `&` + `is_empty` so horizontal/vertical strokes keep their span.
        x0 = max(raw_rect.x0, page_rect.x0)
        y0 = max(raw_rect.y0, page_rect.y0)
        x1 = min(raw_rect.x1, page_rect.x1)
        y1 = min(raw_rect.y1, page_rect.y1)
        if x1 < x0 or y1 < y0 or (x1 == x0 and y1 == y0):
            continue
        rect = pymupdf.Rect(x0, y0, x1, y1)
        if _in_header_or_footer(rect, page_rect):
            continue
        drawing_rects.append(rect)

    if len(drawing_rects) >= MIN_VECTOR_DRAWING_ITEMS:
        vector_bbox = _union_rects(drawing_rects)
        if (vector_bbox.width * vector_bbox.height) > MIN_VECTOR_BBOX_AREA_RATIO * page_area:
            surviving_rects.append(vector_bbox)

    if not surviving_rects:
        return None
    return _union_rects(surviving_rects)


def _parse_figure_json(raw_text: str) -> dict | None:
    """Parse VLM JSON response, stripping markdown code fences. Return None on failure."""
    if not raw_text:
        return None
    cleaned = raw_text.strip()
    fence_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    parsed = None
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if 0 <= start < end:
            try:
                parsed = json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                return None

    if not isinstance(parsed, dict) or not isinstance(parsed.get("relevant"), bool):
        return None

    raw_labels = parsed.get("labels", [])
    if isinstance(raw_labels, list):
        labels = [str(item).strip() for item in raw_labels if str(item).strip()]
    elif isinstance(raw_labels, str) and raw_labels.strip():
        labels = [raw_labels.strip()]
    else:
        labels = []

    return {
        "relevant": parsed["relevant"],
        "diagram_type": str(parsed.get("diagram_type") or "other").strip() or "other",
        "title": str(parsed.get("title") or "").strip(),
        "description": str(parsed.get("description") or "").strip(),
        "labels": labels,
    }


def _format_figure_text(title: str, description: str, labels: list[str]) -> str:
    """Combine title, description, and labels into a single searchable text field."""
    parts = [p for p in (title, description) if p]
    if labels:
        parts.append("Labels: " + ", ".join(labels))
    return "\n".join(parts)


def _describe_scanned_cached(
    page: pymupdf.Page,
    file_hash: str,
    filename: str,
    page_num: int,
    vlm_calls: int,
    max_vlm_pages: int,
) -> tuple[str | None, bool]:
    """Load cached scanned-page text or call VLM if budget remains. Returns (text, made_api_call)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{file_hash}_page_{page_num}.json"

    if cache_path.is_file():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("type") == "scanned" and isinstance(cached.get("text"), str):
            return cached["text"], False

    if vlm_calls >= max_vlm_pages:
        return None, False

    png_bytes = page.get_pixmap(dpi=RENDER_DPI).tobytes("png")
    vlm_text = describe_image(png_bytes, SCANNED_PROMPT)
    if not vlm_text:
        return "", True

    cache_payload = {
        "file_hash": file_hash,
        "file": filename,
        "page": page_num,
        "type": "scanned",
        "text": vlm_text,
    }
    cache_path.write_text(json.dumps(cache_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return vlm_text, True


def _describe_figure_cached(
    page: pymupdf.Page,
    bbox: pymupdf.Rect,
    file_hash: str,
    filename: str,
    page_num: int,
    vlm_calls: int,
    max_vlm_pages: int,
) -> tuple[dict | None, bool]:
    """Load cached figure JSON or render cropped figure at 150 DPI and query VLM.

    Returns:
        (parsed_payload_or_None, made_api_call).
        Cache hits never consume max_vlm_pages. Unparseable responses return (None, True)
        without writing to cache.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{file_hash}_page_{page_num}.json"

    if cache_path.is_file():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("type") == "figure" and isinstance(cached.get("relevant"), bool):
            return cached, False

    if vlm_calls >= max_vlm_pages:
        return None, False

    clip_rect = pymupdf.Rect(
        bbox.x0 - CROP_PADDING_PX,
        bbox.y0 - CROP_PADDING_PX,
        bbox.x1 + CROP_PADDING_PX,
        bbox.y1 + CROP_PADDING_PX,
    ) & page.rect
    png_bytes = page.get_pixmap(dpi=RENDER_DPI, clip=clip_rect).tobytes("png")
    raw_response = describe_image(png_bytes, FIGURE_PROMPT)

    parsed = _parse_figure_json(raw_response)
    if parsed is None:
        return None, True

    cache_payload = {
        "file_hash": file_hash,
        "file": filename,
        "page": page_num,
        "type": "figure",
        "bbox": [round(bbox.x0, 2), round(bbox.y0, 2), round(bbox.x1, 2), round(bbox.y1, 2)],
        **parsed,
    }
    cache_path.write_text(json.dumps(cache_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return cache_payload, True


def _load_pdf_with_stats(
    path: str | Path,
    use_vlm: bool = False,
    max_vlm_pages: int = 20,
) -> tuple[list[dict], dict[str, int]]:
    """Load PDF pages with hybrid VLM support and return (records, stats)."""
    pdf_path = Path(path)
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    stats = {
        "total_pages": 0,
        "skipped_by_filters": 0,
        "sent_to_vlm": 0,
        "rejected_by_vlm": 0,
        "kept": 0,
    }
    file_hash = _file_sha256(pdf_path) if use_vlm else ""
    records: list[dict] = []

    with pymupdf.open(pdf_path) as doc:
        stats["total_pages"] = len(doc)
        repeated_xrefs = _collect_repeated_image_xrefs(doc) if use_vlm else set()

        for page_num, page in enumerate(doc, start=1):
            raw_text = page.get_text("text")
            # Collapse runs of whitespace (newlines, tabs, multiple spaces) into single spaces.
            cleaned_text = " ".join(raw_text.split())

            if len(cleaned_text) < SCANNED_TEXT_CHAR_THRESHOLD:
                # Skip truly blank pages (no text, no images, no drawings).
                if not cleaned_text and not page.get_images() and not page.get_drawings():
                    continue

                if use_vlm:
                    transcribed, called = _describe_scanned_cached(
                        page,
                        file_hash,
                        pdf_path.name,
                        page_num,
                        stats["sent_to_vlm"],
                        max_vlm_pages,
                    )
                    if called:
                        stats["sent_to_vlm"] += 1
                    if transcribed:
                        records.append(
                            {
                                "file": pdf_path.name,
                                "page": page_num,
                                "type": "scanned",
                                "text": transcribed,
                            }
                        )
                        continue

                if cleaned_text:
                    records.append(
                        {
                            "file": pdf_path.name,
                            "page": page_num,
                            "type": "text",
                            "text": cleaned_text,
                        }
                    )
                continue

            records.append(
                {
                    "file": pdf_path.name,
                    "page": page_num,
                    "type": "text",
                    "text": cleaned_text,
                }
            )

            if not use_vlm:
                continue

            bbox = _find_figure_bbox(page, repeated_xrefs)
            if bbox is None:
                stats["skipped_by_filters"] += 1
                continue

            fig_result, called = _describe_figure_cached(
                page,
                bbox,
                file_hash,
                pdf_path.name,
                page_num,
                stats["sent_to_vlm"],
                max_vlm_pages,
            )
            if called:
                stats["sent_to_vlm"] += 1

            if fig_result is None:
                if called:
                    # JSON parsing failed -> treat as not relevant.
                    stats["rejected_by_vlm"] += 1
                continue

            if not fig_result["relevant"]:
                stats["rejected_by_vlm"] += 1
                continue

            figure_text = _format_figure_text(
                fig_result.get("title", ""),
                fig_result.get("description", ""),
                fig_result.get("labels", []),
            )
            if not figure_text:
                stats["rejected_by_vlm"] += 1
                continue

            stats["kept"] += 1
            records.append(
                {
                    "file": pdf_path.name,
                    "page": page_num,
                    "type": "figure",
                    "diagram_type": fig_result.get("diagram_type", "other"),
                    "bbox": fig_result.get(
                        "bbox",
                        [round(bbox.x0, 2), round(bbox.y0, 2), round(bbox.x1, 2), round(bbox.y1, 2)],
                    ),
                    "text": figure_text,
                }
            )

    return records, stats


def load_pdf(
    path: str | Path,
    use_vlm: bool = False,
    max_vlm_pages: int = 20,
) -> list[dict]:
    """Load pages from a PDF file, optionally using a VLM for scanned pages and figures.

    Args:
        path: Path to the PDF file.
        use_vlm: When True, transcribe scanned pages and filter/describe figures via Gemini VLM.
        max_vlm_pages: Maximum number of actual (uncached) VLM API calls to make.

    Returns:
        A list of dicts with "file", "page" (1-indexed), "type" ("text", "scanned",
        or "figure"), and "text" (plus "diagram_type" and "bbox" for figure records).
    """
    records, _ = _load_pdf_with_stats(path, use_vlm=use_vlm, max_vlm_pages=max_vlm_pages)
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Load a PDF and print record counts, VLM filter stats, and a page 1 preview."
    )
    parser.add_argument("pdf_path", help="Path to the PDF file.")
    parser.add_argument(
        "--vlm",
        action="store_true",
        help="Enable VLM transcription for scanned pages and filtering/description for figures.",
    )
    parser.add_argument(
        "--max-vlm-pages",
        type=int,
        default=20,
        help="Maximum number of uncached VLM API calls to make (default: 20).",
    )
    args = parser.parse_args()

    pdf_path = Path(args.pdf_path)
    records, stats = _load_pdf_with_stats(
        pdf_path, use_vlm=args.vlm, max_vlm_pages=args.max_vlm_pages
    )

    text_count = sum(1 for r in records if r["type"] == "text")
    figure_count = sum(1 for r in records if r["type"] == "figure")
    scanned_count = sum(1 for r in records if r["type"] == "scanned")

    print(f"Total pages: {stats['total_pages']}")
    print(f"Non-empty pages: {len({r['page'] for r in records})}")
    print(f"Text records: {text_count}")
    print(f"Figure records: {figure_count}")
    print(f"Scanned records: {scanned_count}")
    print(f"Pages skipped by filters: {stats['skipped_by_filters']}")
    print(f"Pages sent to VLM: {stats['sent_to_vlm']}")
    print(f"Pages rejected by VLM: {stats['rejected_by_vlm']}")
    print(f"Pages kept: {stats['kept']}")

    page_1 = next((r for r in records if r["page"] == 1), None)
    if page_1 is not None:
        print(f"Page 1 (first 300 chars):\n{page_1['text'][:300]}")
    else:
        print("Page 1 (first 300 chars): <empty or unavailable>")
