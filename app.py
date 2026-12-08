import hashlib
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
import uuid

import chromadb
import pymupdf
from sentence_transformers import CrossEncoder, SentenceTransformer
import streamlit as st
import torch

from ingest import (
    BOILERPLATE_MIN_PAGE_RATIO,
    BOILERPLATE_NGRAM_N,
    DOC_TYPES,
    EMBED_BATCH_SIZE,
    EXTRACTABLE_TEXT_WARN_RATIO,
    MAX_VLM_PAGES as MAX_VLM_PAGES_PER_FILE,
    clean_and_chunk_records,
    compute_extractable_text_ratio,
    detect_boilerplate,
    ingest_pdf,
    load_pdf_records,
    upsert_chunks,
)
from llm import generate_text
import quiz as quiz_mod
import rag
import rerank as rerank_mod
import store

from datetime import date, datetime, timezone
import threading

MAX_FILE_MB = 30
MAX_FILE_BYTES = MAX_FILE_MB * 1024 * 1024
MAX_PAGES_PER_FILE = 150
DEFAULT_LLM_CALL_CAP = 30
DEFAULT_DAILY_LLM_CAP = 300
DAILY_QUOTA_EXCEEDED_MSG = "The shared demo quota is used up for today"

PROMPT_CHUNK_SPLIT_RE = re.compile(r"(?m)^\[Source:\s*(.+?),\s*p\.(\d+)\]\n")


class SessionCapError(RuntimeError):
    """Raised cleanly when the per-session LLM call cap has been reached."""


class DailyCapError(RuntimeError):
    """Raised cleanly when the shared daily LLM call cap has been reached."""


@st.cache_resource
def get_embedder() -> SentenceTransformer:
    """Load and cache the shared BGE sentence embedder across reruns."""
    return SentenceTransformer(store.MODEL_NAME)


@st.cache_resource
def get_reranker_model(
    model_name: str = rerank_mod.MODEL_NAME,
    max_length: int = rerank_mod.MAX_LENGTH,
) -> CrossEncoder:
    """Load and cache the CrossEncoder reranker across reruns."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return CrossEncoder(model_name, max_length=max_length, device=device)


@st.cache_resource
def get_ephemeral_chroma_client() -> chromadb.ClientAPI:
    """Return an in-memory ephemeral Chroma client (isolated per session by collection name)."""
    return chromadb.EphemeralClient()


def _resolve_gemini_key() -> bool:
    """Ensure GEMINI_API_KEY is available from env var or st.secrets without displaying or storing it."""
    if os.environ.get("GEMINI_API_KEY"):
        return True
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY")
    except Exception:
        secret_key = None
    if secret_key:
        os.environ["GEMINI_API_KEY"] = str(secret_key)
        return True
    return False


def _wire_pipeline_resources(
    collection_name: str,
    reranker_model: str = rerank_mod.MODEL_NAME,
) -> str:
    """Bind cached embedder, cached reranker, and ephemeral Chroma client into pipeline globals."""
    store._client = get_ephemeral_chroma_client()
    store._model = get_embedder()
    reranker = rerank_mod.Reranker()
    ce = get_reranker_model(reranker_model, rerank_mod.MAX_LENGTH)
    reranker._models[(reranker_model, rerank_mod.MAX_LENGTH)] = ce
    if (reranker_model, rerank_mod.MAX_LENGTH) == (rerank_mod.MODEL_NAME, rerank_mod.MAX_LENGTH):
        reranker._model = ce
    return collection_name


def _validate_uploaded_pdf(name: str, data: bytes) -> tuple[bool, int, str | None]:
    """Validate PDF size (<=30 MB) and page count (<=150 pages). Returns (ok, page_count, error)."""
    if len(data) > MAX_FILE_BYTES:
        size_mb = len(data) / (1024 * 1024)
        return False, 0, f"{name}: size {size_mb:.1f} MB exceeds the {MAX_FILE_MB} MB limit."
    try:
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            page_count = len(doc)
    except Exception as exc:
        return False, 0, f"{name}: unreadable PDF ({exc})."

    if page_count == 0:
        return False, 0, f"{name}: PDF has 0 pages."
    if page_count > MAX_PAGES_PER_FILE:
        return (
            False,
            page_count,
            f"{name}: {page_count} pages exceeds the {MAX_PAGES_PER_FILE}-page limit.",
        )
    return True, page_count, None


def _compute_extractable_text_ratio(records: list[dict], total_pages: int) -> tuple[int, float]:
    """Delegate to ingest.compute_extractable_text_ratio."""
    return compute_extractable_text_ratio(records, total_pages)


def _detect_boilerplate_candidates(records: list[dict], total_pages: int) -> list[tuple[str, int]]:
    """Delegate to ingest.detect_boilerplate."""
    return detect_boilerplate(records, total_pages)


def _ingest_chunks_to_chroma(
    chunks: list[dict],
    doc_type_by_file: dict[str, str],
    collection_name: str,
    embedder: SentenceTransformer,
    chroma_client: chromadb.ClientAPI,
    progress_cb=None,
) -> int:
    """Delegate to ingest.upsert_chunks."""
    return upsert_chunks(
        chunks,
        doc_type_by_file=doc_type_by_file,
        collection_name=collection_name,
        embedder=embedder,
        chroma_client=chroma_client,
        progress_cb=progress_cb,
    )


def _clean_and_chunk_files(
    loaded_files: list[dict],
    selected_boilerplate: list[str],
) -> tuple[list[dict], dict[str, int]]:
    """Clean and chunk loaded file records via ingest.clean_and_chunk_records."""
    all_chunks: list[dict] = []
    chunk_counts_by_file: dict[str, int] = {}
    for item in loaded_files:
        file_chunks = clean_and_chunk_records(
            item["records"],
            boilerplate=selected_boilerplate,
            strategy="clean",
        )
        chunk_counts_by_file[item["name"]] = len(file_chunks)
        all_chunks.extend(file_chunks)
    return all_chunks, chunk_counts_by_file


def _extract_prompt_chunks(prompt: str, question: str) -> list[dict]:
    """Recover [Source: file, p.X] chunks verbatim from rag.py's formatted user prompt."""
    body = prompt
    suffix = f"\n\nQuestion: {question}"
    if body.startswith(rag.PROMPT_PREFIX):
        body = body[len(rag.PROMPT_PREFIX) :]
    if body.endswith(suffix):
        body = body[: -len(suffix)]

    matches = list(PROMPT_CHUNK_SPLIT_RE.finditer(body))
    parsed: list[dict] = []
    for idx, match in enumerate(matches):
        text_start = match.end()
        text_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(body)
        parsed.append(
            {
                "file": match.group(1).strip(),
                "page": int(match.group(2)),
                "text": body[text_start:text_end].strip(),
            }
        )
    return parsed


def _build_cited_chunks(
    result: dict,
    prompt_text: str | None,
    question: str,
    core_hits: list[dict] | None = None,
) -> list[dict]:
    """Match cited (file, page) pairs against context chunks and label hits vs neighbors."""
    if not prompt_text or result.get("abstained"):
        return []

    prompt_chunks = _extract_prompt_chunks(prompt_text, question)
    if core_hits is not None:
        hit_score_by_text: dict[tuple[str, int, str], float | None] = {}
        for h in core_hits:
            norm_txt = " ".join(h.get("text", "").split())
            key = (h["file"], int(h["page"]), norm_txt)
            if key not in hit_score_by_text or hit_score_by_text[key] is None:
                hit_score_by_text[key] = h.get("score")

        annotated: list[dict] = []
        for ch in prompt_chunks:
            key = (ch["file"], ch["page"], " ".join(ch["text"].split()))
            if key in hit_score_by_text:
                annotated.append({**ch, "is_hit": True, "score": hit_score_by_text[key], "neighbor_of": None})
            else:
                annotated.append({**ch, "is_hit": False, "score": None, "neighbor_of": None})

        hit_indices = [i for i, item in enumerate(annotated) if item["is_hit"]]
        for i, item in enumerate(annotated):
            if item["is_hit"]:
                continue
            same_file_nearby = [
                j
                for j in hit_indices
                if annotated[j]["file"] == item["file"]
                and abs(annotated[j]["page"] - item["page"]) <= 1
            ]
            candidates = same_file_nearby or [
                j for j in hit_indices if annotated[j]["file"] == item["file"]
            ] or hit_indices
            if candidates:
                best_j = min(
                    candidates,
                    key=lambda j: (0 if annotated[j]["page"] == item["page"] else 1, abs(j - i)),
                )
                item["neighbor_of"] = annotated[best_j]["page"]
    else:
        score_by_pair = {
            (s["file"], s["page"]): s.get("score")
            for s in result.get("sources", [])
        }
        annotated = [
            {
                **ch,
                "is_hit": score_by_pair.get((ch["file"], ch["page"])) is not None,
                "score": score_by_pair.get((ch["file"], ch["page"])),
                "neighbor_of": None,
            }
            for ch in prompt_chunks
        ]

    cited_pairs = set(rag._parse_citations(result.get("answer", "")))
    return [
        item
        for item in annotated
        if (item["file"], item["page"]) in cited_pairs
    ]


def _clone_file_subset_collection(
    chroma_client: chromadb.ClientAPI,
    parent_collection: str,
    selected_files: list[str],
    sub_name: str,
) -> str:
    """Copy embeddings/documents for selected files into a temporary ephemeral collection."""
    try:
        chroma_client.delete_collection(name=sub_name)
    except Exception:
        pass

    src_col = chroma_client.get_collection(name=parent_collection, embedding_function=None)
    file_filter = (
        {"file": selected_files[0]}
        if len(selected_files) == 1
        else {"file": {"$in": selected_files}}
    )
    raw = src_col.get(
        where=file_filter,
        include=["documents", "metadatas", "embeddings"],
    )
    ids = raw.get("ids") or []
    docs = raw.get("documents") or []
    metas = raw.get("metadatas") or []
    embs = raw.get("embeddings")
    if embs is not None and not isinstance(embs, list):
        embs = embs.tolist()

    dst_col = chroma_client.get_or_create_collection(
        name=sub_name,
        metadata={"hnsw:space": "cosine"},
        embedding_function=None,
    )
    if ids:
        dst_col.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=embs)
    return sub_name


def _quiz_to_markdown(quiz_data: dict) -> str:
    """Export a generated quiz cleanly as Markdown with independent 1..n numbering."""
    lines = ["# Study Quiz"]
    meta_bits = []
    if quiz_data.get("topic"):
        meta_bits.append(f"**Topic:** {quiz_data['topic']}")
    if quiz_data.get("pages"):
        meta_bits.append(f"**Pages:** {', '.join(str(p) for p in quiz_data['pages'])}")
    mix = quiz_data.get("difficulty_mix", {})
    if mix:
        meta_bits.append(
            f"**Difficulty Mix:** recall={mix.get('recall', 0)}, "
            f"understanding={mix.get('understanding', 0)}, application={mix.get('application', 0)}"
        )
    if meta_bits:
        lines.append(" | ".join(meta_bits))
    lines.append("")
    lines.append("## Questions")
    lines.append("")

    letters = "ABCD"
    questions = quiz_data.get("questions", [])
    mcqs = [q for q in questions if q["type"] == "mcq"]
    shorts = [q for q in questions if q["type"] == "short"]

    if mcqs:
        lines.append("### Multiple Choice")
        lines.append("")
        for idx, q in enumerate(mcqs, start=1):
            src = q["source"]
            lines.append(
                f"{idx}. **[{q['difficulty']}]** {q['question']} "
                f"*([{src['file']}, p.{src['page']}])*"
            )
            for opt_i, opt in enumerate(q["options"]):
                lines.append(f"   - {letters[opt_i]}. {opt}")
            lines.append("")

    if shorts:
        lines.append("### Short Answer")
        lines.append("")
        for idx, q in enumerate(shorts, start=1):
            src = q["source"]
            lines.append(
                f"{idx}. **[{q['difficulty']}]** {q['question']} "
                f"*([{src['file']}, p.{src['page']}])*"
            )
            lines.append("")

    lines.append("## Answer Key & Explanations")
    lines.append("")
    if mcqs:
        lines.append("### Multiple Choice")
        lines.append("")
        for idx, q in enumerate(mcqs, start=1):
            src = q["source"]
            ans_i = q["answer_index"]
            lines.append(
                f"{idx}. **{letters[ans_i]}. {q['options'][ans_i]}** "
                f"([{src['file']}, p.{src['page']}], grounding={q['grounding']:.2f})"
            )
            lines.append(f"   - Explanation: {q['explanation']}")
            lines.append("")

    if shorts:
        lines.append("### Short Answer")
        lines.append("")
        for idx, q in enumerate(shorts, start=1):
            src = q["source"]
            lines.append(
                f"{idx}. **{q['answer']}** "
                f"([{src['file']}, p.{src['page']}], grounding={q['grounding']:.2f})"
            )
            if q.get("key_points"):
                lines.append(f"   - Key points: {'; '.join(q['key_points'])}")
            lines.append("")

    return "\n".join(lines).strip() + "\n"


def _init_session_state() -> None:
    """Initialize required per-session state keys once."""
    if "session_id" not in st.session_state:
        st.session_state.session_id = uuid.uuid4().hex
    if "collection_name" not in st.session_state:
        st.session_state.collection_name = f"session_{st.session_state.session_id}"
    if "upload_tmpdir" not in st.session_state:
        st.session_state.upload_tmpdir = Path(tempfile.mkdtemp(prefix="study_ui_"))
    if "llm_calls" not in st.session_state:
        st.session_state.llm_calls = 0
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "ingested_files" not in st.session_state:
        st.session_state.ingested_files = {}
    if "pending_ingest" not in st.session_state:
        st.session_state.pending_ingest = None
    if "quiz_data" not in st.session_state:
        st.session_state.quiz_data = None
    if "quiz_id" not in st.session_state:
        st.session_state.quiz_id = 0
    if "quiz_submitted" not in st.session_state:
        st.session_state.quiz_submitted = False
    if "short_revealed" not in st.session_state:
        st.session_state.short_revealed = {}
    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0


def _reset_session(chroma_client: chromadb.ClientAPI) -> None:
    """Clear current session collection, cached temp files, chat history, quiz, and counters."""
    old_col = st.session_state.get("collection_name")
    if old_col:
        try:
            chroma_client.delete_collection(name=old_col)
        except Exception:
            pass

    old_tmp = st.session_state.get("upload_tmpdir")
    if old_tmp and Path(old_tmp).is_dir():
        shutil.rmtree(old_tmp, ignore_errors=True)

    st.session_state.session_id = uuid.uuid4().hex
    st.session_state.collection_name = f"session_{st.session_state.session_id}"
    st.session_state.upload_tmpdir = Path(tempfile.mkdtemp(prefix="study_ui_"))
    st.session_state.llm_calls = 0
    st.session_state.chat_history = []
    st.session_state.ingested_files = {}
    st.session_state.pending_ingest = None
    st.session_state.quiz_data = None
    st.session_state.quiz_id += 1
    st.session_state.quiz_submitted = False
    st.session_state.short_revealed = {}
    st.session_state.uploader_key += 1


def _get_daily_llm_cap() -> int:
    """Read DAILY_LLM_CAP from environment (default DEFAULT_DAILY_LLM_CAP=300)."""
    raw = os.environ.get("DAILY_LLM_CAP")
    if raw is None or not raw.strip():
        return DEFAULT_DAILY_LLM_CAP
    try:
        return max(0, int(raw.strip()))
    except ValueError:
        return DEFAULT_DAILY_LLM_CAP


def _utc_today() -> date:
    """Return the current UTC date."""
    return datetime.now(timezone.utc).date()


@st.cache_resource
def get_daily_llm_counter() -> dict:
    """Return the process-wide daily LLM call counter shared across all sessions."""
    return {
        "date": _utc_today(),
        "count": 0,
        "lock": threading.Lock(),
    }


def _sync_daily_counter_unlocked(counter: dict, today: date | None = None) -> None:
    """Reset the shared daily counter at UTC midnight (caller must hold counter['lock'])."""
    current_day = today or _utc_today()
    if counter.get("date") != current_day:
        counter["date"] = current_day
        counter["count"] = 0


def get_daily_llm_usage() -> tuple[int, int, date]:
    """Return (used_today, daily_cap, utc_date), resetting on UTC date rollover."""
    counter = get_daily_llm_counter()
    daily_cap = _get_daily_llm_cap()
    with counter["lock"]:
        _sync_daily_counter_unlocked(counter)
        return int(counter["count"]), daily_cap, counter["date"]


def _is_daily_quota_exceeded() -> tuple[bool, int, int]:
    """Return (exceeded, used_today, daily_cap)."""
    used_today, daily_cap, _ = get_daily_llm_usage()
    return used_today >= daily_cap, used_today, daily_cap


def _record_daily_llm_calls(count: int) -> None:
    """Increment the shared daily LLM counter by `count` (resetting on UTC rollover)."""
    if count <= 0:
        return
    counter = get_daily_llm_counter()
    with counter["lock"]:
        _sync_daily_counter_unlocked(counter)
        counter["count"] += int(count)


def _annotate_neighbor_chunks(chunks: list[dict]) -> list[dict]:
    """Normalize `is_hit` and compute `neighbor_of` page labels for retrieved chunks."""
    annotated: list[dict] = []
    for ch in chunks:
        is_hit = ch.get("is_hit", True)
        annotated.append({**ch, "is_hit": is_hit, "neighbor_of": None})

    hit_indices = [i for i, item in enumerate(annotated) if item["is_hit"]]
    for i, item in enumerate(annotated):
        if item["is_hit"]:
            continue
        same_file_nearby = [
            j
            for j in hit_indices
            if annotated[j]["file"] == item["file"]
            and abs(int(annotated[j]["page"]) - int(item["page"])) <= 1
        ]
        candidates = (
            same_file_nearby
            or [j for j in hit_indices if annotated[j]["file"] == item["file"]]
            or hit_indices
        )
        if candidates:
            best_j = min(
                candidates,
                key=lambda j: (0 if annotated[j]["page"] == item["page"] else 1, abs(j - i)),
            )
            item["neighbor_of"] = annotated[best_j]["page"]
    return annotated


def _retrieve_ask_fallback_chunks(question: str, settings: dict) -> tuple[list[dict], float]:
    """Run retrieval-only search for Ask mode without invoking the LLM."""
    _wire_pipeline_resources(st.session_state.collection_name)
    meta: dict = {}
    chunks = rag.retrieve_context(
        question,
        collection=st.session_state.collection_name,
        top_k=settings["top_k"],
        pool=settings["pool"],
        dense_guard=settings["dense_guard"],
        expand=settings["expand"],
        reranker=rerank_mod.MODEL_NAME,
        min_score=None,
        _meta=meta,
    )
    top_score = float(
        meta.get(
            "top_score",
            max((c.get("score") for c in chunks if c.get("score") is not None), default=0.0),
        )
    )
    return _annotate_neighbor_chunks(chunks), top_score


def _retrieve_quiz_fallback_chunks(
    collection: str,
    topic: str | None,
    pages: str | None,
    top_k: int,
    pool: int,
    dense_guard: int,
) -> list[dict]:
    """Run retrieval-only search for Quiz mode without invoking the LLM."""
    _wire_pipeline_resources(collection)
    page_list = quiz_mod._parse_pages(pages)
    if page_list and topic:
        page_chunks = quiz_mod._fetch_text_chunks_for_pages(collection, page_list)
        page_set = set(page_list)
        topic_chunks = [
            c
            for c in rag.retrieve_context(
                topic,
                collection=collection,
                top_k=max(8, top_k),
                pool=pool,
                dense_guard=dense_guard,
                expand=False,
                reranker=rerank_mod.MODEL_NAME,
                min_score=None,
            )
            if c["page"] in page_set
        ]
        seen_ids = {c["id"] for c in topic_chunks}
        raw_chunks = topic_chunks + [c for c in page_chunks if c["id"] not in seen_ids]
    elif page_list:
        raw_chunks = quiz_mod._fetch_text_chunks_for_pages(collection, page_list)
    elif topic:
        raw_chunks = rag.retrieve_context(
            topic,
            collection=collection,
            top_k=max(8, top_k),
            pool=pool,
            dense_guard=dense_guard,
            expand=False,
            reranker=rerank_mod.MODEL_NAME,
            min_score=None,
        )
    else:
        return []

    if not raw_chunks:
        return []
    capped_chunks, _ = quiz_mod._cap_context_chunks(raw_chunks, quiz_mod.MAX_CONTEXT_CHARS)
    selected = capped_chunks or raw_chunks[:1]
    return _annotate_neighbor_chunks(selected)


def _render_quiz_retrieval_fallback() -> None:
    """Display retrieval-only chunks in Quiz tab when daily quota is exhausted."""
    fallback = st.session_state.get("quiz_retrieval_fallback")
    if not fallback or fallback.get("collection_name") != st.session_state.collection_name:
        return
    st.warning(
        f"{DAILY_QUOTA_EXCEEDED_MSG}. Showing top matching chunks in retrieval-only mode (no LLM generation)."
    )
    chunks = fallback.get("chunks") or []
    if not chunks:
        st.info("No matching chunks found for the selected topic/page range.")
        return
    st.caption(f"Showing {len(chunks)} matching chunk(s):")
    for c_idx, ch in enumerate(chunks, start=1):
        st.markdown(f"**{c_idx}. {ch['file']} (p.{ch['page']})**")
        st.write(ch["text"])


def _make_guarded_generate(llm_cap: int, prompt_capture: list[str] | None = None):
    """Wrap llm.generate_text with shared daily + per-session call cap checks."""
    def _guarded(prompt: str, system: str | None = None, temperature: float = 0) -> str:
        counter = get_daily_llm_counter()
        daily_cap = _get_daily_llm_cap()
        with counter["lock"]:
            _sync_daily_counter_unlocked(counter)
            if counter["count"] >= daily_cap:
                raise DailyCapError(DAILY_QUOTA_EXCEEDED_MSG)
            if st.session_state.llm_calls >= llm_cap:
                raise SessionCapError(
                    f"Per-session LLM call limit reached ({st.session_state.llm_calls}/{llm_cap}). "
                    "Click 'Reset session' in the sidebar or increase the cap to continue."
                )
            counter["count"] += 1
            st.session_state.llm_calls += 1
        if prompt_capture is not None:
            prompt_capture.append(prompt)
        return generate_text(prompt, system=system, temperature=temperature)

    return _guarded


def _render_sidebar(chroma_client: chromadb.ClientAPI, key_available: bool) -> dict:
    """Render sidebar settings, session budget status, and reset action."""
    st.sidebar.header("Settings")
    top_k = int(st.sidebar.number_input("Top-k (after rerank)", min_value=1, max_value=15, value=5))
    pool = int(st.sidebar.number_input("Candidate pool", min_value=5, max_value=50, value=20))
    dense_guard = int(st.sidebar.number_input("Dense guard", min_value=0, max_value=5, value=2))
    expand = st.sidebar.checkbox("Expand neighbor context", value=True)
    use_vlm = st.sidebar.checkbox(
        f"VLM figure/scan analysis (max {MAX_VLM_PAGES_PER_FILE} pages/file)",
        value=False,
    )
    llm_cap = int(
        st.sidebar.number_input(
            "Max LLM calls per session",
            min_value=1,
            max_value=500,
            value=DEFAULT_LLM_CALL_CAP,
        )
    )

    st.sidebar.divider()
    if key_available:
        st.sidebar.success("Gemini API key: Configured")
    else:
        st.sidebar.warning(
            "Gemini API key: Not configured. Set GEMINI_API_KEY in the environment or st.secrets."
        )

    used = st.session_state.llm_calls
    st.sidebar.caption(f"Session LLM calls: {used} / {llm_cap}")
    st.sidebar.progress(min(1.0, used / max(1, llm_cap)))
    if used >= llm_cap:
        st.sidebar.warning(
            f"Session limit reached ({used}/{llm_cap}). Reset session to continue."
        )

    daily_used, daily_cap, utc_day = get_daily_llm_usage()
    st.sidebar.caption(
        f"Shared daily LLM calls (UTC {utc_day.isoformat()}): {daily_used} / {daily_cap}"
    )
    st.sidebar.progress(min(1.0, daily_used / max(1, daily_cap)))
    if daily_used >= daily_cap:
        st.sidebar.warning(
            f"{DAILY_QUOTA_EXCEEDED_MSG} ({daily_used}/{daily_cap}). Retrieval-only mode active."
        )

    if st.sidebar.button("Reset session", use_container_width=True):
        _reset_session(chroma_client)
        st.rerun()

    st.sidebar.info(
        "Text from your PDFs is sent to Google's Gemini API to generate answers and quizzes. "
        "Don't upload confidential material. Files are processed in memory for this session only."
    )

    return {
        "top_k": top_k,
        "pool": pool,
        "dense_guard": dense_guard,
        "expand": expand,
        "use_vlm": use_vlm,
        "llm_cap": llm_cap,
    }


def _render_upload_section(settings: dict) -> None:
    """Render PDF uploader, boilerplate review, and ephemeral Chroma indexing."""
    with st.expander("Upload & Ingest Study PDFs", expanded=not bool(st.session_state.ingested_files)):
        uploaded_files = st.file_uploader(
            f"Select PDFs (max {MAX_FILE_MB} MB & {MAX_PAGES_PER_FILE} pages per file)",
            type=["pdf"],
            accept_multiple_files=True,
            key=f"uploader_{st.session_state.uploader_key}",
        )

        valid_entries: list[dict] = []
        if uploaded_files:
            seen_names: set[str] = set()
            for idx, uf in enumerate(uploaded_files):
                safe_name = Path(uf.name).name
                raw_bytes = uf.getvalue()
                ok, page_count, err = _validate_uploaded_pdf(safe_name, raw_bytes)
                if not ok:
                    st.error(err)
                    continue
                if safe_name in seen_names:
                    st.warning(f"Duplicate filename {safe_name!r} skipped.")
                    continue
                seen_names.add(safe_name)
                col1, col2 = st.columns([3, 1])
                col1.write(f"**{safe_name}** — {page_count} pages ({len(raw_bytes) / (1024 * 1024):.1f} MB)")
                doc_type = col2.selectbox(
                    "Type",
                    options=list(DOC_TYPES),
                    index=0,
                    key=f"doctype_{st.session_state.uploader_key}_{idx}_{safe_name}",
                )
                valid_entries.append(
                    {
                        "name": safe_name,
                        "bytes": raw_bytes,
                        "page_count": page_count,
                        "doc_type": doc_type,
                    }
                )

        if valid_entries and st.button("1. Load PDFs & Detect Boilerplate"):
            daily_exceeded, _, _ = _is_daily_quota_exceeded()
            if settings["use_vlm"] and daily_exceeded:
                st.warning(
                    f"{DAILY_QUOTA_EXCEEDED_MSG}. Turn off VLM analysis before loading to use retrieval-only mode."
                )
            elif settings["use_vlm"] and st.session_state.llm_calls >= settings["llm_cap"]:
                st.warning(
                    f"Per-session LLM limit reached ({st.session_state.llm_calls}/{settings['llm_cap']}). "
                    "Turn off VLM analysis or reset the session before loading."
                )
            else:
                tmpdir: Path = st.session_state.upload_tmpdir
                loaded_files: list[dict] = []
                warnings_list: list[str] = []
                detected_map: dict[str, int] = {}
                progress = st.progress(0.0, text="Loading PDFs...")

                for i, entry in enumerate(valid_entries):
                    fname = entry["name"]
                    target_path = tmpdir / fname
                    target_path.write_bytes(entry["bytes"])

                    remaining_llm = max(0, settings["llm_cap"] - st.session_state.llm_calls)
                    _, daily_used_now, daily_cap_now = _is_daily_quota_exceeded()
                    remaining_daily = max(0, daily_cap_now - daily_used_now)
                    vlm_budget = (
                        min(MAX_VLM_PAGES_PER_FILE, remaining_llm, remaining_daily)
                        if settings["use_vlm"]
                        else 0
                    )

                    records, stats = load_pdf_records(
                        target_path,
                        vlm=settings["use_vlm"],
                        max_vlm_pages=vlm_budget,
                    )
                    if settings["use_vlm"] and stats["sent_to_vlm"] > 0:
                        st.session_state.llm_calls += stats["sent_to_vlm"]
                        _record_daily_llm_calls(stats["sent_to_vlm"])

                    ext_count, ext_ratio = compute_extractable_text_ratio(records, stats["total_pages"])
                    if ext_ratio < EXTRACTABLE_TEXT_WARN_RATIO:
                        warnings_list.append(
                            f"{fname}: only {ext_count}/{stats['total_pages']} pages ({ext_ratio:.0%}) "
                            "have extractable text (<50%). Consider enabling VLM analysis."
                        )

                    for gram, pcount in detect_boilerplate(records, stats["total_pages"]):
                        detected_map[gram] = max(detected_map.get(gram, 0), pcount)

                    loaded_files.append(
                        {
                            "name": fname,
                            "path": target_path,
                            "doc_type": entry["doc_type"],
                            "total_pages": stats["total_pages"],
                            "extractable_pages": ext_count,
                            "text_ratio": ext_ratio,
                            "records": records,
                            "stats": stats,
                        }
                    )
                    progress.progress((i + 1) / len(valid_entries), text=f"Loaded {fname}")

                st.session_state.pending_ingest = {
                    "files": loaded_files,
                    "warnings": warnings_list,
                    "boilerplate": sorted(detected_map.items(), key=lambda x: (-x[1], x[0])),
                    "batch_id": uuid.uuid4().hex,
                }
                st.rerun()

        pending = st.session_state.pending_ingest
        if pending:
            for warn_msg in pending["warnings"]:
                st.warning(warn_msg)

            st.subheader("Review Auto-Detected Boilerplate (6-word n-grams on >=25% pages)")
            selected_bp: list[str] = []
            if not pending["boilerplate"]:
                st.caption("No repeated 6-word boilerplate phrases detected.")
            else:
                st.caption("Untick any technical phrase you want to KEEP before chunking:")
                batch_id = pending["batch_id"]
                for g_idx, (gram, pcount) in enumerate(pending["boilerplate"]):
                    ticked = st.checkbox(
                        f"{gram} ({pcount} pages)",
                        value=True,
                        key=f"bp_{batch_id}_{g_idx}",
                    )
                    if ticked:
                        selected_bp.append(gram)

            if st.button("2. Chunk & Index Selected Files", type="primary"):
                embedder = get_embedder()
                chroma_client = get_ephemeral_chroma_client()
                files_to_ingest = pending["files"]
                idx_bar = st.progress(0.0, text="Embedding and indexing chunks...")
                total_chunks_indexed = 0
                counts_by_file: dict[str, int] = {}

                for f_idx, f in enumerate(files_to_ingest):
                    summary = ingest_pdf(
                        f["path"],
                        doc_type=f["doc_type"],
                        collection=st.session_state.collection_name,
                        boilerplate=selected_bp,
                        auto_boilerplate=False,
                        vlm=settings["use_vlm"],
                        embedder=embedder,
                        chroma_client=chroma_client,
                        preloaded=(f["records"], f["stats"]),
                        progress_cb=lambda done, total, fi=f_idx, n=len(files_to_ingest), fn=f["name"]: idx_bar.progress(
                            min(1.0, (fi + done / max(1, total)) / max(1, n)),
                            text=f"Indexed {done}/{total} chunks in {fn}",
                        ),
                    )
                    counts_by_file[f["name"]] = summary["total_chunks"]
                    total_chunks_indexed += summary["total_chunks"]

                if total_chunks_indexed == 0:
                    st.error("No usable chunks (>= 50 chars) remained after cleaning.")
                else:
                    for f in files_to_ingest:
                        st.session_state.ingested_files[f["name"]] = {
                            "doc_type": f["doc_type"],
                            "pages": f["total_pages"],
                            "chunks": counts_by_file.get(f["name"], 0),
                            "text_ratio": f["text_ratio"],
                        }
                    st.session_state.pending_ingest = None
                    st.rerun()

        if st.session_state.ingested_files:
            st.markdown("**Indexed in current session:**")
            for fname, meta in st.session_state.ingested_files.items():
                st.caption(
                    f"- {fname} [{meta['doc_type']}] — {meta['pages']} pages, {meta['chunks']} chunks"
                )


def _render_ask_tab(settings: dict) -> None:
    """Render the RAG chat tab with inline citations, source chunks, and distinct abstention card."""
    if not st.session_state.ingested_files:
        st.info("Upload and index at least one PDF above to start asking questions.")
        return

    daily_exceeded, _, _ = _is_daily_quota_exceeded()
    has_retrieval_only_turn = any(
        t.get("retrieval_only") for t in st.session_state.chat_history if t.get("role") == "assistant"
    )
    if daily_exceeded and not has_retrieval_only_turn:
        st.warning(
            f"{DAILY_QUOTA_EXCEEDED_MSG}. Retrieval-only mode active: showing top matching chunks with file and page (no generation)."
        )

    for turn in st.session_state.chat_history:
        with st.chat_message(turn["role"]):
            if turn["role"] == "user":
                st.write(turn["content"])
                continue

            if turn.get("retrieval_only"):
                st.warning(
                    f"{DAILY_QUOTA_EXCEEDED_MSG}. Retrieval-only mode: showing top matching chunks with file and page (no generation)."
                )
                st.caption(
                    f"Top similarity score: {turn.get('top_score', 0.0):.4f} | "
                    f"Elapsed: {turn['elapsed']:.2f}s"
                )
                chunks = turn.get("chunks") or []
                if chunks:
                    for c_idx, ch in enumerate(chunks, start=1):
                        if ch.get("is_hit", True):
                            meta_txt = "hit"
                        elif ch.get("neighbor_of") is not None:
                            meta_txt = f"neighbor of p.{ch['neighbor_of']}"
                        else:
                            meta_txt = "neighbor"
                        st.markdown(f"**{c_idx}. {ch['file']} (p.{ch['page']}, {meta_txt})**")
                        st.write(ch["text"])
                else:
                    st.info("No matching chunks found in the uploaded material.")
                continue

            res = turn["result"]
            if res.get("abstained"):
                with st.container(border=True):
                    st.warning(
                        f"**{res['answer']}**\n\n"
                        f"Top similarity score: `{res['top_score']:.4f}` "
                        f"(gate threshold: `{rag.MIN_SCORE:.2f}`, reason: `{res['abstained']}`)"
                    )
            else:
                st.markdown(turn["content"])
                st.caption(
                    f"Top similarity score: {res['top_score']:.4f} | "
                    f"Elapsed: {turn['elapsed']:.2f}s"
                )
                cited = turn.get("cited_chunks") or []
                with st.expander(f"Sources ({len(cited)} cited chunk(s))"):
                    if cited:
                        for c_idx, ch in enumerate(cited, start=1):
                            if ch.get("is_hit") and ch.get("score") is not None:
                                meta_txt = f"score={ch['score']:.4f}"
                            elif not ch.get("is_hit") and ch.get("neighbor_of") is not None:
                                meta_txt = f"neighbor of p.{ch['neighbor_of']}"
                            elif not ch.get("is_hit"):
                                meta_txt = "neighbor"
                            else:
                                meta_txt = "hit"
                            st.markdown(f"**{c_idx}. {ch['file']} (p.{ch['page']}, {meta_txt})**")
                            st.write(ch["text"])
                    elif res.get("sources"):
                        for src in res["sources"]:
                            st.write(f"- {src['file']}, p.{src['page']} ({src['type']})")
                    else:
                        st.caption("No source chunks matched inline citations.")
            if res.get("abstained"):
                st.caption(f"Elapsed: {turn['elapsed']:.2f}s")

    question = st.chat_input("Ask a question about your uploaded material...")
    if not question:
        return

    st.session_state.chat_history.append({"role": "user", "content": question})
    _wire_pipeline_resources(st.session_state.collection_name)

    captured_prompts: list[str] = []
    guarded_llm = _make_guarded_generate(settings["llm_cap"], prompt_capture=captured_prompts)

    t0 = time.perf_counter()
    try:
        if daily_exceeded:
            raise DailyCapError(DAILY_QUOTA_EXCEEDED_MSG)
        res = rag.answer(
            question,
            collection_name=st.session_state.collection_name,
            top_k=settings["top_k"],
            pool=settings["pool"],
            dense_guard=settings["dense_guard"],
            use_expand=settings["expand"],
            reranker_model=rerank_mod.MODEL_NAME,
            generate_fn=guarded_llm,
        )
    except DailyCapError:
        chunks, top_score = _retrieve_ask_fallback_chunks(question, settings)
        elapsed = time.perf_counter() - t0
        st.session_state.chat_history.append(
            {
                "role": "assistant",
                "retrieval_only": True,
                "content": DAILY_QUOTA_EXCEEDED_MSG,
                "top_score": top_score,
                "chunks": chunks,
                "elapsed": elapsed,
            }
        )
        st.rerun()
    except SessionCapError as cap_exc:
        st.session_state.chat_history.pop()
        st.warning(str(cap_exc))
        return
    except Exception as exc:
        st.session_state.chat_history.pop()
        st.error(f"Error generating answer: {exc}")
        return

    elapsed = time.perf_counter() - t0
    prompt_used = captured_prompts[-1] if captured_prompts else None
    core_hits = None
    if prompt_used and not res.get("abstained"):
        core_hits = rag.retrieve_context(
            question,
            collection=st.session_state.collection_name,
            top_k=settings["top_k"],
            pool=settings["pool"],
            dense_guard=settings["dense_guard"],
            expand=False,
            reranker=rerank_mod.MODEL_NAME,
        )
    cited_chunks = _build_cited_chunks(res, prompt_used, question, core_hits=core_hits)

    st.session_state.chat_history.append(
        {
            "role": "assistant",
            "content": res["answer"],
            "result": res,
            "cited_chunks": cited_chunks,
            "elapsed": elapsed,
        }
    )
    st.rerun()


def _render_quiz_tab(settings: dict) -> None:
    """Render quiz configuration, interactive MCQs/short answers, self-grading, and Markdown export."""
    if not st.session_state.ingested_files:
        st.info("Upload and index at least one PDF above before generating a quiz.")
        return

    all_files = sorted(st.session_state.ingested_files.keys())
    selected_files = st.multiselect(
        "Source files",
        options=all_files,
        default=all_files,
    )
    col_t, col_p = st.columns(2)
    topic_str = col_t.text_input("Topic (optional if page range is specified)", value="")
    pages_str = col_p.text_input("Page range (optional, e.g. 1-5 or 45-48)", value="")

    col_m, col_s = st.columns(2)
    n_mcq = int(col_m.number_input("MCQ count", min_value=0, max_value=15, value=5))
    n_short = int(col_s.number_input("Short-answer count", min_value=0, max_value=15, value=3))

    st.caption("Difficulty mix target across questions:")
    d1, d2, d3 = st.columns(3)
    target_recall = int(d1.number_input("Recall", min_value=0, max_value=15, value=3))
    target_under = int(d2.number_input("Understanding", min_value=0, max_value=15, value=3))
    target_app = int(d3.number_input("Application", min_value=0, max_value=15, value=2))

    if st.button("Generate Quiz", type="primary"):
        if not selected_files:
            st.warning("Select at least one file.")
        elif not topic_str.strip() and not pages_str.strip():
            st.warning("Enter a topic, a page range, or both.")
        elif n_mcq + n_short == 0:
            st.warning("Request at least 1 MCQ or short-answer question.")
        else:
            _wire_pipeline_resources(st.session_state.collection_name)
            chroma_client = get_ephemeral_chroma_client()
            target_collection = st.session_state.collection_name
            sub_created = False

            if set(selected_files) != set(all_files):
                sub_hash = hashlib.sha256("|".join(selected_files).encode("utf-8")).hexdigest()[:12]
                sub_name = f"{st.session_state.collection_name}_sub_{sub_hash}"
                target_collection = _clone_file_subset_collection(
                    chroma_client,
                    st.session_state.collection_name,
                    selected_files,
                    sub_name,
                )
                sub_created = True

            guarded_llm = _make_guarded_generate(settings["llm_cap"])
            req_mix = {
                "recall": target_recall,
                "understanding": target_under,
                "application": target_app,
            }
            try:
                daily_exceeded, _, _ = _is_daily_quota_exceeded()
                if daily_exceeded:
                    raise DailyCapError(DAILY_QUOTA_EXCEEDED_MSG)
                quiz_res = quiz_mod.generate_quiz(
                    collection=target_collection,
                    topic=topic_str.strip() or None,
                    pages=pages_str.strip() or None,
                    n_mcq=n_mcq,
                    n_short=n_short,
                    difficulty_mix=req_mix,
                    generate_fn=guarded_llm,
                )
                st.session_state.quiz_retrieval_fallback = None
                st.session_state.quiz_data = quiz_res
                st.session_state.quiz_id += 1
                st.session_state.quiz_submitted = False
                st.session_state.short_revealed = {}
                st.rerun()
            except DailyCapError:
                chunks = _retrieve_quiz_fallback_chunks(
                    collection=target_collection,
                    topic=topic_str.strip() or None,
                    pages=pages_str.strip() or None,
                    top_k=settings["top_k"],
                    pool=settings["pool"],
                    dense_guard=settings["dense_guard"],
                )
                st.session_state.quiz_retrieval_fallback = {
                    "collection_name": st.session_state.collection_name,
                    "topic": topic_str.strip() or None,
                    "pages": pages_str.strip() or None,
                    "chunks": chunks,
                }
                st.session_state.quiz_data = None
                st.rerun()
            except SessionCapError as cap_exc:
                st.warning(str(cap_exc))
            except Exception as exc:
                st.error(f"Quiz generation failed: {exc}")
            finally:
                if sub_created:
                    try:
                        chroma_client.delete_collection(name=target_collection)
                    except Exception:
                        pass

    _render_quiz_retrieval_fallback()
    fallback_state = st.session_state.get("quiz_retrieval_fallback")
    if (
        not fallback_state
        or fallback_state.get("collection_name") != st.session_state.collection_name
    ) and _is_daily_quota_exceeded()[0]:
        st.warning(
            f"{DAILY_QUOTA_EXCEEDED_MSG}. Generating a quiz will fall back to retrieval-only mode (showing matching chunks, no LLM generation)."
        )

    quiz_data = st.session_state.quiz_data
    if not quiz_data:
        return

    quiz_id = st.session_state.quiz_id
    req_mix = quiz_data.get("requested_difficulty_mix") or {}
    act_mix = quiz_data.get("difficulty_mix") or {}
    req_counts = quiz_data.get("requested") or {}
    st.info(
        f"Kept: {quiz_data['kept']} (MCQ={quiz_data['kept_mcq']}/{req_counts.get('mcq', quiz_data['kept_mcq'])}, "
        f"Short={quiz_data['kept_short']}/{req_counts.get('short', quiz_data['kept_short'])}) | "
        f"Dropped: {quiz_data['dropped']} | Leak flags: {quiz_data.get('leak_flags', 0)} | "
        f"Off-topic distractors: {quiz_data.get('off_topic_distractors', 0)} | "
        f"Mix (req->act): recall={req_mix.get('recall', 0)}->{act_mix.get('recall', 0)}, "
        f"understanding={req_mix.get('understanding', 0)}->{act_mix.get('understanding', 0)}, "
        f"application={req_mix.get('application', 0)}->{act_mix.get('application', 0)}"
    )

    st.download_button(
        "Download Quiz as Markdown",
        data=_quiz_to_markdown(quiz_data),
        file_name=f"quiz_{quiz_id}.md",
        mime="text/markdown",
    )

    questions = quiz_data.get("questions", [])
    mcqs = list(enumerate([q for q in questions if q["type"] == "mcq"], start=1))
    shorts = list(enumerate([q for q in questions if q["type"] == "short"], start=1))

    if mcqs:
        st.subheader("Multiple Choice")
        for idx, q in mcqs:
            src = q["source"]
            st.markdown(f"**Q{idx}. [{q['difficulty']}] {q['question']}** *({src['file']}, p.{src['page']})*")
            choice = st.radio(
                f"Select answer for Q{idx}",
                options=list(range(len(q["options"]))),
                format_func=lambda o_i, opts=q["options"]: f"{'ABCD'[o_i]}. {opts[o_i]}",
                index=None,
                key=f"mcq_{quiz_id}_{idx}",
                label_visibility="collapsed",
            )
            if st.session_state.quiz_submitted:
                ans_idx = q["answer_index"]
                if choice == ans_idx:
                    st.success(f"Correct! ({'ABCD'[ans_idx]}. {q['options'][ans_idx]})")
                else:
                    st.error(
                        f"Incorrect — Correct answer: {'ABCD'[ans_idx]}. {q['options'][ans_idx]}"
                    )
                st.caption(
                    f"Explanation: {q['explanation']} | Source: {src['file']}, p.{src['page']} | "
                    f"Grounding: {q['grounding']:.2f}"
                )

        if st.button("Submit MCQs", key=f"submit_mcqs_{quiz_id}"):
            st.session_state.quiz_submitted = True
            st.rerun()

        if st.session_state.quiz_submitted:
            correct_count = sum(
                1
                for idx, q in mcqs
                if st.session_state.get(f"mcq_{quiz_id}_{idx}") == q["answer_index"]
            )
            pct = (correct_count / len(mcqs)) * 100.0
            st.metric("MCQ Score", f"{correct_count} / {len(mcqs)} ({pct:.0f}%)")

    if shorts:
        st.subheader("Short Answer")
        for idx, q in shorts:
            src = q["source"]
            st.markdown(f"**Q{idx}. [{q['difficulty']}] {q['question']}** *({src['file']}, p.{src['page']})*")
            st.text_area(
                f"Your answer for Q{idx}",
                key=f"short_draft_{quiz_id}_{idx}",
                height=80,
                label_visibility="collapsed",
                placeholder="Write your answer here before revealing...",
            )
            if st.button("Reveal Answer", key=f"reveal_short_{quiz_id}_{idx}"):
                st.session_state.short_revealed[idx] = True

            if st.session_state.short_revealed.get(idx):
                st.info(
                    f"**Model Answer:** {q['answer']}\n\n"
                    f"**Key points:** {'; '.join(q['key_points'])}\n\n"
                    f"Source: {src['file']}, p.{src['page']} | Grounding: {q['grounding']:.2f}"
                )
                st.radio(
                    f"Self-grade Q{idx}",
                    options=["Ungraded", "Correct", "Partial", "Needs review"],
                    key=f"self_grade_{quiz_id}_{idx}",
                    horizontal=True,
                )

        graded_vals = [
            st.session_state.get(f"self_grade_{quiz_id}_{idx}", "Ungraded")
            for idx, _ in shorts
        ]
        done_grades = [g for g in graded_vals if g != "Ungraded"]
        if done_grades:
            corr = sum(1 for g in done_grades if g == "Correct")
            part = sum(1 for g in done_grades if g == "Partial")
            rev = sum(1 for g in done_grades if g == "Needs review")
            st.caption(
                f"Short-answer self-grade ({len(done_grades)}/{len(shorts)} graded): "
                f"Correct={corr}, Partial={part}, Needs review={rev}"
            )


def main() -> None:
    """Entry point for the Streamlit Study Assistant UI."""
    st.set_page_config(page_title="Study Assistant", layout="wide")
    st.title("Study Assistant")

    _init_session_state()
    key_ok = _resolve_gemini_key()
    chroma_client = get_ephemeral_chroma_client()
    settings = _render_sidebar(chroma_client, key_available=key_ok)

    _render_upload_section(settings)

    ask_tab, quiz_tab = st.tabs(["Ask", "Quiz"])
    with ask_tab:
        _render_ask_tab(settings)
    with quiz_tab:
        _render_quiz_tab(settings)


if __name__ == "__main__":
    main()
