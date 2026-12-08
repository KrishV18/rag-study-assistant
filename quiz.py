import argparse
from collections import Counter
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re

from sklearn.feature_extraction.text import TfidfVectorizer

import eval as retrieval_eval
from llm import generate_text
from rag import retrieve_context
import store

QUIZ_PROMPT_VERSION = "v3"
QUIZ_TEMPERATURE = 0.4
MAX_CONTEXT_CHARS = 8000
LOW_GROUNDING_THRESHOLD = 0.5
LEAK_OVERLAP_THRESHOLD = 0.7
LEAK_MIN_DISTINCTIVE_WORDS = 4
LEAK_QUIZ_FREQ_THRESHOLD = 3
LEAK_COLLECTION_DF_RATIO = 0.05
DISTRACTOR_COSINE_THRESHOLD = 0.05
MAX_EXTRA_CALLS = 2
VALID_DIFFICULTIES = ("recall", "understanding", "application")
CACHE_DIR = Path(__file__).resolve().parent / ".cache" / "quiz"
AUDIT_DIR = Path(__file__).resolve().parent / "audit"

BANNED_OPTION_PHRASES = (
    "all of the above",
    "none of the above",
)

STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "because", "been", "being",
    "between", "both", "but", "by", "can", "could", "did", "do", "does",
    "doing", "during", "each", "for", "from", "had", "has", "have", "having",
    "he", "her", "here", "hers", "herself", "him", "himself", "his", "how",
    "i", "if", "in", "into", "is", "it", "its", "itself", "just", "may",
    "me", "might", "more", "most", "must", "my", "myself", "no", "nor", "not",
    "of", "off", "on", "once", "only", "or", "other", "our", "ours", "ourselves",
    "out", "over", "own", "same", "shall", "she", "should", "since", "so",
    "some", "such", "than", "that", "the", "their", "theirs", "them",
    "themselves", "then", "there", "these", "they", "this", "those", "through",
    "to", "too", "under", "until", "up", "very", "was", "we", "were", "what",
    "when", "where", "which", "while", "who", "whom", "why", "will", "with",
    "would", "you", "your", "yours", "yourself", "yourselves",
    "answer", "correct", "option", "question", "explanation",
})

QUIZ_SYSTEM_PROMPT = (
    "You are an expert study quiz generator. Return valid JSON ONLY (no markdown fences, "
    "no prose, no commentary).\n"
    "Strict rules:\n"
    "1. Use ONLY facts directly stated in the provided chunks; never use outside knowledge.\n"
    "2. Each question MUST be fully answerable from a SINGLE provided chunk and MUST set "
    '"source": {"file": "<exact file>", "page": <int>} to that exact chunk\'s file and page.\n'
    "3. Output JSON matching this exact schema:\n"
    '   {"questions":[\n'
    '     {"type":"mcq","difficulty":"recall|understanding|application","question":str,'
    '"options":[4 strings],"answer_index":int,"explanation":str,"source":{"file":str,"page":int}},\n'
    '     {"type":"short","difficulty":"recall|understanding|application","question":str,'
    '"answer":str,"key_points":[str],"source":{"file":str,"page":int}}\n'
    "   ]}\n"
    "4. Label every question with difficulty: recall, understanding, or application. "
    "Include 1-2 application/scenario questions when the chunks allow, alongside recall and understanding.\n"
    "5. For every MCQ: provide 4 distinct options with answer_index (0-3) pointing to the single correct option. "
    "Wrong options MUST be real, plausible terms or statements from the SAME concept or page as the correct answer "
    "(sibling items, near-misses, or commonly confused alternatives), never from unrelated chapters and never absurd "
    '(e.g., "any number including zero"). Keep all 4 options similar in length and grammatical form, and NEVER use '
    '"all of the above" or "none of the above".\n'
    "6. Produce no duplicate or near-duplicate questions, and ensure no question's stem or options leak another question's answer."
)


def _parse_pages(pages: str | list[int] | tuple[int, ...] | set[int] | None) -> list[int]:
    """Parse page specifications such as '54-60', '54,56-58', or integer iterables."""
    if pages is None:
        return []
    if isinstance(pages, (list, tuple, set, range)):
        parsed = sorted(set(int(p) for p in pages))
        if any(p <= 0 for p in parsed):
            raise ValueError("All page numbers must be positive integers.")
        return parsed
    if not isinstance(pages, str) or not pages.strip():
        raise ValueError(f"Invalid pages specification: {pages!r}")

    result: set[int] = set()
    for part in pages.split(","):
        token = part.strip()
        if not token:
            continue
        match = re.fullmatch(r"(\d+)(?:\s*-\s*(\d+))?", token)
        if not match:
            raise ValueError(f"Invalid page range token: {token!r}")
        start = int(match.group(1))
        end = int(match.group(2)) if match.group(2) is not None else start
        if start <= 0 or end < start:
            raise ValueError(f"Invalid page range: {token!r}")
        result.update(range(start, end + 1))

    if not result:
        raise ValueError(f"Empty page range: {pages!r}")
    return sorted(result)


def _fetch_text_chunks_for_pages(collection: str, page_list: list[int]) -> list[dict]:
    """Fetch all type='text' chunks for the given page numbers in reading order."""
    if not page_list:
        return []
    client = store._get_client()
    col = client.get_collection(name=collection, embedding_function=None)
    page_filter = (
        {"page": page_list[0]}
        if len(page_list) == 1
        else {"page": {"$in": page_list}}
    )
    raw = col.get(
        where={"$and": [{"type": "text"}, page_filter]},
        include=["documents", "metadatas"],
    )
    chunks: list[dict] = []
    for cid, doc_text, meta in zip(
        raw.get("ids") or [],
        raw.get("documents") or [],
        raw.get("metadatas") or [],
    ):
        chunks.append(
            {
                "id": cid,
                "text": doc_text,
                "file": meta["file"],
                "page": meta["page"],
                "type": meta["type"],
                "chunk_index": meta["chunk_index"],
                "score": None,
            }
        )
    chunks.sort(key=lambda c: (c["file"], c["page"], c["chunk_index"]))
    return chunks


def _cap_context_chunks(
    chunks: list[dict],
    max_chars: int = MAX_CONTEXT_CHARS,
) -> tuple[list[dict], str]:
    """Cap selected chunks to max_chars and return (kept_chunks, formatted_context_text)."""
    kept: list[dict] = []
    blocks: list[str] = []
    used_chars = 0

    for chunk in chunks:
        block = f"[Source: {chunk['file']}, p.{chunk['page']}]\n{chunk['text']}"
        sep_len = 2 if blocks else 0
        if used_chars + sep_len + len(block) <= max_chars:
            kept.append(chunk)
            blocks.append(block)
            used_chars += sep_len + len(block)
        elif not blocks:
            # First chunk alone exceeds max_chars: keep prefix so context is non-empty.
            header = f"[Source: {chunk['file']}, p.{chunk['page']}]\n"
            budget = max(0, max_chars - len(header))
            trimmed = dict(chunk)
            trimmed["text"] = chunk["text"][:budget]
            kept.append(trimmed)
            blocks.append(header + trimmed["text"])
            break
        else:
            # Stop at first chunk that would overflow so page/rank ordering stays contiguous.
            break

    return kept, "\n\n".join(blocks)


def _strip_json_fences(raw_text: str) -> str:
    """Strip markdown ```json fences and isolate the JSON object."""
    text = raw_text.strip()
    fence_match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()
    elif "{" in text and "}" in text:
        start = text.find("{")
        end = text.rfind("}")
        if start <= end:
            text = text[start : end + 1]
    return text


def _content_words(text: str) -> list[str]:
    """Extract alphanumeric normalized words excluding stopwords."""
    tokens = re.findall(r"[a-z0-9]+", retrieval_eval.normalize(text))
    filtered = [w for w in tokens if w not in STOPWORDS]
    return filtered if filtered else tokens


def _compute_grounding(question_obj: dict, page_vocab: set[str]) -> float:
    """Fraction of content words in the answer (and MCQ explanation) found on the cited page."""
    if question_obj["type"] == "mcq":
        correct_opt = question_obj["options"][question_obj["answer_index"]]
        ref_text = f"{correct_opt} {question_obj['explanation']}"
    else:
        ref_text = question_obj["answer"]

    words = _content_words(ref_text)
    if not words:
        return 0.0
    hits = sum(1 for w in words if w in page_vocab)
    return hits / len(words)


def _validate_questions(
    raw_response: str,
    allowed_pages: set[int],
    page_vocab_by_page: dict[int, set[str]],
    file_page_vocab: dict[tuple[str, int], set[str]],
    seen_norm_questions: set[str],
    need_mcq: int,
    need_short: int,
) -> tuple[list[dict], int, bool]:
    """Validate LLM quiz JSON strictly; return (kept_questions, dropped_count, parse_ok)."""
    cleaned = _strip_json_fences(raw_response)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        return [], 0, False

    if not isinstance(parsed, dict) or not isinstance(parsed.get("questions"), list):
        return [], 0, False

    kept: list[dict] = []
    kept_mcq = 0
    kept_short = 0
    dropped = 0

    for item in parsed["questions"]:
        if not isinstance(item, dict):
            dropped += 1
            continue

        qtype = item.get("type")
        if qtype not in ("mcq", "short"):
            dropped += 1
            continue

        diff = item.get("difficulty")
        if not isinstance(diff, str) or diff.strip().lower() not in VALID_DIFFICULTIES:
            dropped += 1
            continue
        difficulty = diff.strip().lower()

        qtext = item.get("question")
        if not isinstance(qtext, str) or not qtext.strip():
            dropped += 1
            continue

        norm_q = retrieval_eval.normalize(qtext)
        if not norm_q or norm_q in seen_norm_questions:
            dropped += 1
            continue

        source = item.get("source")
        if not isinstance(source, dict):
            dropped += 1
            continue
        src_file = source.get("file")
        src_page = source.get("page")
        if (
            not isinstance(src_file, str)
            or not src_file.strip()
            or isinstance(src_page, bool)
            or not isinstance(src_page, int)
            or src_page not in allowed_pages
        ):
            dropped += 1
            continue

        if qtype == "mcq":
            options = item.get("options")
            ans_idx = item.get("answer_index")
            explanation = item.get("explanation")
            if (
                not isinstance(options, list)
                or len(options) != 4
                or any(not isinstance(opt, str) or not opt.strip() for opt in options)
            ):
                dropped += 1
                continue
            norm_opts = [retrieval_eval.normalize(opt) for opt in options]
            if any(not no for no in norm_opts) or len(set(norm_opts)) != 4:
                dropped += 1
                continue
            if any(phrase in no for no in norm_opts for phrase in BANNED_OPTION_PHRASES):
                dropped += 1
                continue
            if (
                isinstance(ans_idx, bool)
                or not isinstance(ans_idx, int)
                or not (0 <= ans_idx < 4)
            ):
                dropped += 1
                continue
            if not isinstance(explanation, str) or not explanation.strip():
                dropped += 1
                continue
            if kept_mcq >= need_mcq:
                continue

            validated = {
                "type": "mcq",
                "difficulty": difficulty,
                "question": qtext.strip(),
                "options": [opt.strip() for opt in options],
                "answer_index": ans_idx,
                "explanation": explanation.strip(),
                "source": {"file": src_file.strip(), "page": src_page},
            }
            kept_mcq += 1

        else:  # qtype == "short"
            ans = item.get("answer")
            key_points = item.get("key_points")
            if not isinstance(ans, str) or not ans.strip():
                dropped += 1
                continue
            if (
                not isinstance(key_points, list)
                or not key_points
                or any(not isinstance(kp, str) or not kp.strip() for kp in key_points)
            ):
                dropped += 1
                continue
            if kept_short >= need_short:
                continue

            validated = {
                "type": "short",
                "difficulty": difficulty,
                "question": qtext.strip(),
                "answer": ans.strip(),
                "key_points": [kp.strip() for kp in key_points],
                "source": {"file": src_file.strip(), "page": src_page},
            }
            kept_short += 1

        seen_norm_questions.add(norm_q)
        vocab = file_page_vocab.get(
            (validated["source"]["file"], validated["source"]["page"]),
            page_vocab_by_page[validated["source"]["page"]],
        )
        grounding = _compute_grounding(validated, vocab)
        validated["grounding"] = round(grounding, 4)
        validated["low_grounding"] = grounding < LOW_GROUNDING_THRESHOLD
        kept.append(validated)

    return kept, dropped, True


def _get_collection_stats(
    collection: str,
    df_ratio: float = LEAK_COLLECTION_DF_RATIO,
) -> tuple[list[str], set[str]]:
    """Fetch collection documents once and return (docs, words in >df_ratio of chunks)."""
    client = store._get_client()
    col = client.get_collection(name=collection, embedding_function=None)
    raw = col.get(include=["documents"])
    docs = [doc for doc in (raw.get("documents") or []) if isinstance(doc, str) and doc.strip()]
    if not docs:
        return [], set()

    df_counts: Counter[str] = Counter()
    for doc in docs:
        words = set(re.findall(r"[a-z0-9]+", retrieval_eval.normalize(doc)))
        df_counts.update(words)

    cutoff = len(docs) * df_ratio
    common_words = {word for word, count in df_counts.items() if count > cutoff}
    return docs, common_words


def _extract_excluded_context_words(
    topic: str | None = None,
    pages: str | list[int] | tuple[int, ...] | set[int] | None = None,
    collection_common_words: set[str] | None = None,
) -> set[str]:
    """Collect non-distinctive words from stopwords, topic, page range, and frequent chunks."""
    excluded = set(STOPWORDS)
    if topic:
        excluded.update(re.findall(r"[a-z0-9]+", retrieval_eval.normalize(topic)))
    if pages is not None:
        excluded.update({"page", "pages"})
        if isinstance(pages, str):
            excluded.update(re.findall(r"[a-z0-9]+", retrieval_eval.normalize(pages)))
            try:
                for p in _parse_pages(pages):
                    excluded.add(str(p))
            except ValueError:
                pass
        else:
            for p in pages:
                excluded.add(str(p))
    if collection_common_words:
        excluded.update(collection_common_words)
    return excluded


def leak_check(
    questions: list[dict],
    topic: str | None = None,
    pages: str | list[int] | tuple[int, ...] | set[int] | None = None,
    collection_common_words: set[str] | None = None,
) -> list[int]:
    """Flag questions whose stem or options reveal another question's answer/key_points.

    Excludes stopwords, topic/page-range words, words appearing in 3+ quiz questions, and words
    appearing in >5% of collection chunks. Only checks answers/key_points with >=4 distinctive
    words, flagging at >=0.7 overlap or a shared distinctive bigram. Marks the revealing question
    (stem/options) rather than the question whose answer was revealed.
    """
    if len(questions) < 2:
        for q in questions:
            q["leak_flag"] = False
        return []

    base_excluded = _extract_excluded_context_words(topic, pages, collection_common_words)

    quiz_word_freq: Counter[str] = Counter()
    for q in questions:
        parts = [q.get("question", ""), *q.get("options", [])]
        if q["type"] == "mcq":
            parts.append(q["options"][q["answer_index"]])
        else:
            parts.append(q.get("answer", ""))
            parts.extend(q.get("key_points", []))
        q_words = set(re.findall(r"[a-z0-9]+", retrieval_eval.normalize(" ".join(parts))))
        quiz_word_freq.update(q_words)

    quiz_common = {
        word for word, count in quiz_word_freq.items() if count >= LEAK_QUIZ_FREQ_THRESHOLD
    }
    excluded = base_excluded | quiz_common

    revealing_segments: list[list[tuple[set[str], set[tuple[str, str]]]]] = []
    for q in questions:
        raw_segs = [q["question"], *q.get("options", [])]
        parsed_segs: list[tuple[set[str], set[tuple[str, str]]]] = []
        for seg in raw_segs:
            tokens = re.findall(r"[a-z0-9]+", retrieval_eval.normalize(seg))
            parsed_segs.append((set(tokens), set(zip(tokens, tokens[1:]))))
        revealing_segments.append(parsed_segs)

    flagged: set[int] = set()
    for i, q in enumerate(questions):
        if q["type"] == "mcq":
            targets = [q["options"][q["answer_index"]]]
        else:
            targets = [q["answer"], *q["key_points"]]

        for target_text in targets:
            raw_tokens = re.findall(r"[a-z0-9]+", retrieval_eval.normalize(target_text))
            dist_unique = {w for w in raw_tokens if w not in excluded}
            if len(dist_unique) < LEAK_MIN_DISTINCTIVE_WORDS:
                continue

            t_bigrams = {
                (raw_tokens[k], raw_tokens[k + 1])
                for k in range(len(raw_tokens) - 1)
                if raw_tokens[k] in dist_unique and raw_tokens[k + 1] in dist_unique
            }

            for j, segs_j in enumerate(revealing_segments):
                if i == j:
                    continue
                for seg_vocab, seg_bigrams in segs_j:
                    overlap = sum(1 for w in dist_unique if w in seg_vocab) / len(dist_unique)
                    if overlap >= LEAK_OVERLAP_THRESHOLD or bool(t_bigrams & seg_bigrams):
                        # Mark question j that contains the revealing stem/option text.
                        flagged.add(j)
                        break

    for idx, q in enumerate(questions):
        q["leak_flag"] = idx in flagged

    return sorted(flagged)


def _build_tfidf_vectorizer(
    collection_docs: list[str],
    fallback_docs: list[str] | None = None,
) -> TfidfVectorizer | None:
    """Fit a TF-IDF vectorizer over collection chunk texts (using collection IDF)."""
    corpus = [
        retrieval_eval.normalize(d)
        for d in (collection_docs if collection_docs else (fallback_docs or []))
        if d and retrieval_eval.normalize(d)
    ]
    if not corpus:
        return None
    vectorizer = TfidfVectorizer(
        lowercase=True,
        token_pattern=r"(?u)\b[a-z0-9]+\b",
        stop_words=list(STOPWORDS),
        smooth_idf=True,
    )
    try:
        vectorizer.fit(corpus)
    except ValueError:
        return None
    return vectorizer


def distractor_check(
    questions: list[dict],
    page_texts_by_page: dict[int, str],
    file_page_texts: dict[tuple[str, int], str],
    vectorizer: TfidfVectorizer | None = None,
    collection_docs: list[str] | None = None,
) -> tuple[list[int], int]:
    """Compute TF-IDF cosine between wrong MCQ options and cited page chunks; flag < 0.05."""
    if vectorizer is None:
        docs_for_idf = collection_docs if collection_docs else list(page_texts_by_page.values())
        vectorizer = _build_tfidf_vectorizer(docs_for_idf, fallback_docs=list(page_texts_by_page.values()))

    flagged_indices: list[int] = []
    off_topic_option_count = 0

    for i, q in enumerate(questions):
        if q["type"] != "mcq":
            q["distractor_cosines"] = []
            q["off_topic_options"] = []
            q["off_topic_flag"] = False
            continue

        src = q["source"]
        cited_raw = file_page_texts.get(
            (src["file"], src["page"]),
            page_texts_by_page.get(src["page"], ""),
        )
        cited_norm = retrieval_eval.normalize(cited_raw)
        ans_idx = q["answer_index"]
        cosines: list[dict] = []
        off_topic_opts: list[int] = []

        if vectorizer is not None and cited_norm:
            page_vec = vectorizer.transform([cited_norm])
            wrong_indices = [opt_i for opt_i in range(len(q["options"])) if opt_i != ans_idx]
            wrong_norms = [retrieval_eval.normalize(q["options"][opt_i]) for opt_i in wrong_indices]
            opt_vecs = vectorizer.transform(wrong_norms)
            sims = (opt_vecs @ page_vec.T).toarray().ravel()
            for opt_i, cos_val in zip(wrong_indices, sims):
                score = float(cos_val)
                cosines.append({"option_index": opt_i, "cosine": round(score, 4)})
                if score < DISTRACTOR_COSINE_THRESHOLD:
                    off_topic_opts.append(opt_i)
        else:
            for opt_i in range(len(q["options"])):
                if opt_i != ans_idx:
                    cosines.append({"option_index": opt_i, "cosine": 0.0})
                    off_topic_opts.append(opt_i)

        q["distractor_cosines"] = cosines
        q["off_topic_options"] = off_topic_opts
        q["off_topic_flag"] = bool(off_topic_opts)
        off_topic_option_count += len(off_topic_opts)
        if off_topic_opts:
            flagged_indices.append(i)

    return flagged_indices, off_topic_option_count


def _resolve_difficulty_mix(
    n_mcq: int,
    n_short: int,
    difficulty_mix: dict[str, int] | None = None,
) -> dict[str, int]:
    """Compute a normalized requested difficulty mix summing to n_mcq + n_short."""
    total = n_mcq + n_short
    if total <= 0:
        return {d: 0 for d in VALID_DIFFICULTIES}

    if difficulty_mix is None:
        app_target = min(2, max(1, total // 4)) if total >= 3 else 0
        rem = total - app_target
        rec_target = (rem + 1) // 2
        und_target = rem - rec_target
        return {
            "recall": rec_target,
            "understanding": und_target,
            "application": app_target,
        }

    cleaned = {d: max(0, int(difficulty_mix.get(d, 0))) for d in VALID_DIFFICULTIES}
    s = sum(cleaned.values())
    if s == total:
        return cleaned
    if s == 0:
        return _resolve_difficulty_mix(n_mcq, n_short, None)

    # Largest-remainder scaling when caller's weights differ from total question count.
    exact = {d: cleaned[d] * total / s for d in VALID_DIFFICULTIES}
    floored = {d: int(exact[d]) for d in VALID_DIFFICULTIES}
    leftover = total - sum(floored.values())
    for d in sorted(VALID_DIFFICULTIES, key=lambda k: exact[k] - floored[k], reverse=True)[:leftover]:
        floored[d] += 1
    return floored


def _compute_topup_difficulty_mix(
    kept: list[dict],
    requested_mix: dict[str, int],
    missing_total: int,
) -> tuple[dict[str, int], list[str]]:
    """Allocate missing_total top-up slots prioritizing missing difficulties first."""
    actual = {
        d: sum(1 for q in kept if q["difficulty"] == d)
        for d in VALID_DIFFICULTIES
    }
    deficits = {d: max(0, requested_mix[d] - actual[d]) for d in VALID_DIFFICULTIES}
    ordered_missing = [
        d for d in sorted(VALID_DIFFICULTIES, key=lambda k: (-deficits[k], VALID_DIFFICULTIES.index(k)))
        if deficits[d] > 0
    ]

    alloc = {d: 0 for d in VALID_DIFFICULTIES}
    rem = missing_total
    for d in ordered_missing:
        take = min(deficits[d], rem)
        alloc[d] += take
        rem -= take
        if rem == 0:
            break

    if rem > 0:
        fallback_order = sorted(
            VALID_DIFFICULTIES,
            key=lambda k: (-requested_mix[k], VALID_DIFFICULTIES.index(k)),
        )
        idx = 0
        while rem > 0:
            alloc[fallback_order[idx % len(fallback_order)]] += 1
            rem -= 1
            idx += 1

    return alloc, ordered_missing


def _load_exclude_questions(exclude_file: str | Path | None) -> list[str]:
    """Load previously asked questions from JSON (supports list[str], list[dict], or quiz dict)."""
    if not exclude_file:
        return []
    path = Path(exclude_file)
    if not path.is_file():
        print(f"WARNING: Exclude file not found ({path}); proceeding without excluded questions.")
        return []

    raw = json.loads(path.read_text(encoding="utf-8"))
    items = raw.get("questions", []) if isinstance(raw, dict) else raw
    if not isinstance(items, list):
        raise ValueError(f"Unsupported exclude file format in {path}")

    extracted: list[str] = []
    for item in items:
        if isinstance(item, str) and item.strip():
            extracted.append(item.strip())
        elif isinstance(item, dict) and isinstance(item.get("question"), str) and item["question"].strip():
            extracted.append(item["question"].strip())
    return extracted


def _write_audit_csv(questions: list[dict], audit_dir: Path, timestamp: str) -> Path:
    """Write audit/quiz_<timestamp>.csv with blank manual grading columns."""
    audit_dir.mkdir(parents=True, exist_ok=True)
    csv_path = audit_dir / f"quiz_{timestamp}.csv"
    headers = [
        "idx",
        "type",
        "difficulty",
        "question",
        "page",
        "grounding",
        "flags",
        "in_pdf",
        "one_correct",
        "not_guessable",
        "notes",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(headers)
        for idx, q in enumerate(questions, start=1):
            active_flags: list[str] = []
            if q.get("low_grounding"):
                active_flags.append("low_grounding")
            if q.get("leak_flag"):
                active_flags.append("leak")
            if q.get("off_topic_flag"):
                active_flags.append("off_topic_distractor")
            writer.writerow(
                [
                    idx,
                    q["type"],
                    q["difficulty"],
                    q["question"],
                    q["source"]["page"],
                    f"{q['grounding']:.4f}",
                    ";".join(active_flags),
                    "",
                    "",
                    "",
                    "",
                ]
            )
    return csv_path


def _build_quiz_prompt(
    context_text: str,
    n_mcq: int,
    n_short: int,
    topic: str | None = None,
    difficulty_mix: dict[str, int] | None = None,
    priority_difficulties: list[str] | None = None,
    existing_questions: list[str] | None = None,
    regen_reasons: list[str] | None = None,
) -> str:
    """Build the user prompt requesting exact counts, difficulty mix, and exclusions."""
    focus = f"Topic focus: {topic}\n" if topic else ""
    diff_line = ""
    if difficulty_mix:
        mix_fmt = ", ".join(f"{d}={difficulty_mix.get(d, 0)}" for d in VALID_DIFFICULTIES)
        diff_line = f"Target difficulty counts: {mix_fmt}.\n"
    if priority_difficulties:
        diff_line += (
            f"Prioritize generating these missing difficulties FIRST: {', '.join(priority_difficulties)}.\n"
        )

    avoid_block = ""
    if existing_questions:
        listed = "\n".join(f"- {q}" for q in existing_questions)
        avoid_block = (
            "\nDo NOT repeat, paraphrase, or overlap any of these excluded/existing questions:\n"
            f"{listed}\n"
        )
    feedback_block = ""
    if regen_reasons:
        notes = "\n".join(f"- {r}" for r in regen_reasons)
        feedback_block = (
            "\nFix these issues from the previous attempt:\n"
            f"{notes}\n"
        )
    return (
        f"{focus}"
        f"Generate exactly {n_mcq} 'mcq' questions and {n_short} 'short' questions "
        f"using ONLY the chunks below.\n"
        f"{diff_line}"
        f"{avoid_block}"
        f"{feedback_block}\n"
        f"Chunks:\n{context_text}"
    )


def _quiz_cache_key(context_text: str, params: dict) -> str:
    """Compute SHA-256 cache key from prompt version, context text, and parameters."""
    payload = json.dumps(
        {
            "prompt_version": QUIZ_PROMPT_VERSION,
            "context": context_text,
            "params": params,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def generate_quiz(
    collection: str = "clean",
    topic: str | None = None,
    pages: str | list[int] | tuple[int, ...] | set[int] | None = None,
    n_mcq: int = 5,
    n_short: int = 3,
    difficulty_mix: dict[str, int] | None = None,
    exclude_questions: list[str] | tuple[str, ...] | set[str] | None = None,
    cache_dir: Path = CACHE_DIR,
    audit_dir: Path = AUDIT_DIR,
    generate_fn=None,
) -> dict:
    """Generate, validate, leak/TF-IDF-check, top-up (<=2 extra calls), audit CSV, and cache a quiz."""
    if n_mcq < 0 or n_short < 0 or (n_mcq + n_short) == 0:
        raise ValueError("Requested n_mcq + n_short must be positive.")
    if not topic and pages is None:
        raise ValueError("Provide topic, pages, or both.")

    requested_mix = _resolve_difficulty_mix(n_mcq, n_short, difficulty_mix)
    excluded_raw = [q.strip() for q in (exclude_questions or []) if isinstance(q, str) and q.strip()]
    excluded_norm = sorted({
        norm for norm in (retrieval_eval.normalize(q) for q in excluded_raw) if norm
    })

    page_list = _parse_pages(pages)
    if page_list and topic:
        page_chunks = _fetch_text_chunks_for_pages(collection, page_list)
        page_set = set(page_list)
        topic_chunks = [
            c
            for c in retrieve_context(topic, collection=collection, top_k=8, expand=False)
            if c["page"] in page_set
        ]
        seen_ids = {c["id"] for c in topic_chunks}
        raw_chunks = topic_chunks + [c for c in page_chunks if c["id"] not in seen_ids]
    elif page_list:
        raw_chunks = _fetch_text_chunks_for_pages(collection, page_list)
    else:
        raw_chunks = retrieve_context(
            topic,
            collection=collection,
            top_k=8,
            expand=False,
        )

    if not raw_chunks:
        raise ValueError("No chunks found for the specified topic/pages.")

    context_chunks, context_text = _cap_context_chunks(raw_chunks, MAX_CONTEXT_CHARS)

    page_texts_list: dict[int, list[str]] = {}
    file_page_texts_list: dict[tuple[str, int], list[str]] = {}
    for chunk in context_chunks:
        page_texts_list.setdefault(chunk["page"], []).append(chunk["text"])
        file_page_texts_list.setdefault((chunk["file"], chunk["page"]), []).append(chunk["text"])

    allowed_pages = set(page_texts_list.keys())
    page_texts_by_page = {p: " ".join(txts) for p, txts in page_texts_list.items()}
    file_page_texts = {fp: " ".join(txts) for fp, txts in file_page_texts_list.items()}
    page_vocab_by_page = {
        p: set(re.findall(r"[a-z0-9]+", retrieval_eval.normalize(txt)))
        for p, txt in page_texts_by_page.items()
    }
    file_page_vocab = {
        fp: set(re.findall(r"[a-z0-9]+", retrieval_eval.normalize(txt)))
        for fp, txt in file_page_texts.items()
    }

    params = {
        "collection": collection,
        "topic": topic,
        "pages": page_list,
        "n_mcq": n_mcq,
        "n_short": n_short,
        "difficulty_mix": requested_mix,
        "temperature": QUIZ_TEMPERATURE,
        "excluded": excluded_norm,
    }
    cache_key = _quiz_cache_key(context_text, params)
    cache_file = cache_dir / f"{cache_key}.json"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if cache_file.is_file():
        cached_payload = json.loads(cache_file.read_text(encoding="utf-8"))
        cached_payload["cached"] = True
        audit_path = _write_audit_csv(cached_payload["questions"], audit_dir, timestamp)
        cached_payload["audit_csv"] = str(audit_path)
        return cached_payload

    collection_docs, collection_common_words = _get_collection_stats(collection)
    tfidf_vectorizer = _build_tfidf_vectorizer(
        collection_docs,
        fallback_docs=list(page_texts_by_page.values()),
    )

    def _call_llm(prompt_text: str) -> str:
        if generate_fn is not None:
            return generate_fn(
                prompt_text,
                system=QUIZ_SYSTEM_PROMPT,
                temperature=QUIZ_TEMPERATURE,
            )
        return generate_text(
            prompt_text,
            system=QUIZ_SYSTEM_PROMPT,
            temperature=QUIZ_TEMPERATURE,
        )

    seen_norm_questions: set[str] = set(excluded_norm)
    rejected_questions_raw: list[str] = []
    total_dropped = 0
    leak_flags_total = 0
    off_topic_distractors_total = 0
    extra_calls = 0

    first_prompt = _build_quiz_prompt(
        context_text,
        n_mcq,
        n_short,
        topic=topic,
        difficulty_mix=requested_mix,
        existing_questions=excluded_raw or None,
    )
    raw_first = _call_llm(first_prompt)
    batch1, dropped1, parse_ok1 = _validate_questions(
        raw_first,
        allowed_pages=allowed_pages,
        page_vocab_by_page=page_vocab_by_page,
        file_page_vocab=file_page_vocab,
        seen_norm_questions=seen_norm_questions,
        need_mcq=n_mcq,
        need_short=n_short,
    )
    if not parse_ok1:
        print("WARNING: Initial quiz response was not valid JSON; requesting top-up.")
    total_dropped += dropped1 if parse_ok1 else (n_mcq + n_short)

    leak_idx1 = set(
        leak_check(
            batch1,
            topic=topic,
            pages=page_list or pages,
            collection_common_words=collection_common_words,
        )
    )
    off_idx1_list, off_opt_count1 = distractor_check(
        batch1,
        page_texts_by_page,
        file_page_texts,
        vectorizer=tfidf_vectorizer,
        collection_docs=collection_docs,
    )
    off_idx1 = set(off_idx1_list)
    flagged_idx1 = leak_idx1 | off_idx1

    leak_flags_total += len(leak_idx1)
    off_topic_distractors_total += off_opt_count1
    total_dropped += len(flagged_idx1)
    for idx in flagged_idx1:
        rejected_questions_raw.append(batch1[idx]["question"])

    kept_questions = [q for idx, q in enumerate(batch1) if idx not in flagged_idx1]

    for _ in range(MAX_EXTRA_CALLS):
        cur_mcq = sum(1 for q in kept_questions if q["type"] == "mcq")
        cur_short = sum(1 for q in kept_questions if q["type"] == "short")
        missing_mcq = max(0, n_mcq - cur_mcq)
        missing_short = max(0, n_short - cur_short)
        missing_total = missing_mcq + missing_short
        if missing_total == 0:
            break

        extra_calls += 1
        topup_mix, priority_diffs = _compute_topup_difficulty_mix(
            kept_questions, requested_mix, missing_total
        )
        regen_reasons: list[str] = []
        if leak_flags_total > 0:
            regen_reasons.append(
                "Avoid putting revealing terms from another question's answer in stems or options."
            )
        if off_topic_distractors_total > 0:
            regen_reasons.append(
                "Ensure every wrong MCQ option comes from concepts directly on the cited page."
            )

        avoid_list = (
            excluded_raw
            + [q["question"] for q in kept_questions]
            + rejected_questions_raw
        )
        topup_prompt = _build_quiz_prompt(
            context_text,
            missing_mcq,
            missing_short,
            topic=topic,
            difficulty_mix=topup_mix,
            priority_difficulties=priority_diffs,
            existing_questions=avoid_list or None,
            regen_reasons=regen_reasons or None,
        )
        raw_next = _call_llm(topup_prompt)
        batch_next, dropped_next, parse_ok_next = _validate_questions(
            raw_next,
            allowed_pages=allowed_pages,
            page_vocab_by_page=page_vocab_by_page,
            file_page_vocab=file_page_vocab,
            seen_norm_questions=seen_norm_questions,
            need_mcq=missing_mcq,
            need_short=missing_short,
        )
        if not parse_ok_next:
            print("WARNING: Top-up quiz response was not valid JSON.")
        total_dropped += dropped_next if parse_ok_next else missing_total

        combined = kept_questions + batch_next
        leak_idx_c = set(
            leak_check(
                combined,
                topic=topic,
                pages=page_list or pages,
                collection_common_words=collection_common_words,
            )
        )
        off_idx_c_list, off_opt_count_c = distractor_check(
            combined,
            page_texts_by_page,
            file_page_texts,
            vectorizer=tfidf_vectorizer,
            collection_docs=collection_docs,
        )
        off_idx_c = set(off_idx_c_list)
        still_flagged = leak_idx_c | off_idx_c

        leak_flags_total += len(leak_idx_c)
        off_topic_distractors_total += off_opt_count_c
        total_dropped += len(still_flagged)
        for idx in still_flagged:
            rejected_questions_raw.append(combined[idx]["question"])

        kept_questions = [q for idx, q in enumerate(combined) if idx not in still_flagged]

    kept_mcq = sum(1 for q in kept_questions if q["type"] == "mcq")
    kept_short = sum(1 for q in kept_questions if q["type"] == "short")
    low_grounding_count = sum(1 for q in kept_questions if q["low_grounding"])
    actual_mix = {
        diff: sum(1 for q in kept_questions if q["difficulty"] == diff)
        for diff in VALID_DIFFICULTIES
    }

    result = {
        "prompt_version": QUIZ_PROMPT_VERSION,
        "collection": collection,
        "topic": topic,
        "pages": page_list,
        "requested": {"mcq": n_mcq, "short": n_short},
        "delivered": {"mcq": kept_mcq, "short": kept_short},
        "requested_difficulty_mix": requested_mix,
        "difficulty_mix": actual_mix,
        "context_chars": len(context_text),
        "context_pages": sorted(allowed_pages),
        "retry_used": extra_calls > 0,
        "extra_calls": extra_calls,
        "kept": len(kept_questions),
        "kept_mcq": kept_mcq,
        "kept_short": kept_short,
        "dropped": total_dropped,
        "leak_flags": leak_flags_total,
        "off_topic_distractors": off_topic_distractors_total,
        "low_grounding_count": low_grounding_count,
        "cached": False,
        "questions": kept_questions,
    }

    if kept_questions:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    audit_path = _write_audit_csv(kept_questions, audit_dir, timestamp)
    result["audit_csv"] = str(audit_path)
    return result


def _print_quiz(quiz: dict, show_answers: bool = False) -> None:
    """Format and print the generated quiz and validation summary."""
    letters = "ABCD"
    questions = quiz["questions"]
    mcqs = [q for q in questions if q["type"] == "mcq"]
    shorts = [q for q in questions if q["type"] == "short"]

    if mcqs:
        print("=== Multiple Choice ===")
    for idx, q in enumerate(mcqs, start=1):
        src = q["source"]
        ground_flag = " [LOW GROUNDING]" if q["low_grounding"] else ""
        print(
            f"{idx}. [MCQ | {q['difficulty']}] {q['question']} "
            f"({src['file']}, p.{src['page']})"
        )
        for opt_idx, opt in enumerate(q["options"]):
            print(f"   {letters[opt_idx]}. {opt}")
        if show_answers:
            ans_idx = q["answer_index"]
            print(
                f"   Answer: {letters[ans_idx]}. {q['options'][ans_idx]} "
                f"(grounding={q['grounding']:.2f}{ground_flag})"
            )
            print(f"   Explanation: {q['explanation']}")
        print()

    if shorts:
        print("=== Short Answer ===")
    for idx, q in enumerate(shorts, start=1):
        src = q["source"]
        ground_flag = " [LOW GROUNDING]" if q["low_grounding"] else ""
        print(
            f"{idx}. [SHORT | {q['difficulty']}] {q['question']} "
            f"({src['file']}, p.{src['page']})"
        )
        if show_answers:
            print(f"   Answer: {q['answer']} (grounding={q['grounding']:.2f}{ground_flag})")
            print(f"   Key points: {'; '.join(q['key_points'])}")
        print()

    req_mix = quiz.get("requested_difficulty_mix") or {}
    act_mix = quiz.get("difficulty_mix") or {}
    mix_str = ", ".join(
        f"{d}={req_mix.get(d, 0)}->{act_mix.get(d, 0)}"
        for d in VALID_DIFFICULTIES
    )
    print(
        f"Summary: kept={quiz['kept']} (mcq={quiz['kept_mcq']}/{quiz['requested']['mcq']}, "
        f"short={quiz['kept_short']}/{quiz['requested']['short']}) | "
        f"dropped={quiz['dropped']} | leak_flags={quiz['leak_flags']} | "
        f"off_topic_distractors={quiz['off_topic_distractors']} | "
        f"low_grounding={quiz['low_grounding_count']} | "
        f"difficulty(req->act)=[{mix_str}] | extra_calls={quiz.get('extra_calls', 0)} | "
        f"cached={quiz['cached']}"
    )
    if quiz.get("audit_csv"):
        print(f"Audit CSV: {quiz['audit_csv']}")


def _parse_difficulty_mix_arg(spec: str | None) -> dict[str, int] | None:
    """Parse --difficulty-mix like '3,3,2' or 'recall=3,understanding=3,application=2'."""
    if not spec or not spec.strip():
        return None
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    if all("=" in p for p in parts):
        parsed = {}
        for p in parts:
            k, v = p.split("=", 1)
            k_norm = k.strip().lower()
            if k_norm not in VALID_DIFFICULTIES:
                raise ValueError(f"Unknown difficulty key: {k_norm!r}")
            parsed[k_norm] = int(v.strip())
        return parsed
    if len(parts) == 3:
        return {
            "recall": int(parts[0]),
            "understanding": int(parts[1]),
            "application": int(parts[2]),
        }
    raise ValueError(
        "Difficulty mix must be 'R,U,A' or 'recall=R,understanding=U,application=A'."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate a grounded MCQ + short-answer quiz from study notes."
    )
    parser.add_argument(
        "--collection",
        default="clean",
        help="ChromaDB collection name (default: clean).",
    )
    parser.add_argument("--topic", help="Topic query string to retrieve chunks.")
    parser.add_argument("--pages", help="Page range or list, e.g. '54-60' or '8,10-12'.")
    parser.add_argument("--mcq", type=int, default=5, help="Number of MCQ questions (default: 5).")
    parser.add_argument("--short", type=int, default=3, help="Number of short-answer questions (default: 3).")
    parser.add_argument(
        "--difficulty-mix",
        help="Difficulty target as 'R,U,A' or 'recall=R,understanding=U,application=A'.",
    )
    parser.add_argument(
        "--exclude-file",
        help="Path to JSON file of earlier questions to exclude (normalized match).",
    )
    parser.add_argument(
        "--show-answers",
        action="store_true",
        help="Display answers, explanations/key points, and grounding scores.",
    )
    args = parser.parse_args()

    if not args.topic and not args.pages:
        parser.error("Provide --topic, --pages, or both.")

    excluded = _load_exclude_questions(args.exclude_file)
    diff_mix = _parse_difficulty_mix_arg(args.difficulty_mix)
    quiz_result = generate_quiz(
        collection=args.collection,
        topic=args.topic,
        pages=args.pages,
        n_mcq=args.mcq,
        n_short=args.short,
        difficulty_mix=diff_mix,
        exclude_questions=excluded,
    )
    _print_quiz(quiz_result, show_answers=args.show_answers)
