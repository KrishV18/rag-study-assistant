import argparse
from collections import defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import eval as retrieval_eval
import rag
from rerank import MODEL_NAME as DEFAULT_RERANKER, MAX_LENGTH as DEFAULT_RERANK_MAX_LEN

RESULTS_DIR = Path(__file__).resolve().parent / "results"
CACHE_DIR = Path(__file__).resolve().parent / ".cache" / "answers"
MISSING_NOTES_LINE_RE = re.compile(r"(?im)^[ \t]*missing from your notes\b.*$")


def _sanitize_config_name(name: str) -> str:
    """Sanitize a config label so it is safe in report filenames."""
    cleaned = re.sub(r'[<>:"/\\|?*\s]+', "-", name.strip())
    if not cleaned:
        raise ValueError("Config name must not be empty.")
    return cleaned


def _extract_context_text(prompt: str, question: str) -> str:
    """Recover exact formatted context text from rag.py's user prompt."""
    suffix = f"\n\nQuestion: {question}"
    if prompt.startswith(rag.PROMPT_PREFIX) and prompt.endswith(suffix):
        return prompt[len(rag.PROMPT_PREFIX):-len(suffix)]
    return prompt


def _cache_key(prompt_version: str, question: str, context_text: str) -> str:
    """Hash (PROMPT_VERSION, question, context_text) into a deterministic SHA-256 key."""
    payload = json.dumps(
        [prompt_version, question, context_text],
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _is_abstention(answer_text: str, abstained_flag: str | None) -> bool:
    """Return True if the response abstained via threshold, NOT_FOUND, or Not found message."""
    if abstained_flag in ("threshold", "llm"):
        return True
    stripped = answer_text.strip().rstrip(".").lower()
    return stripped in ("not_found", "not found in your material")


def _strip_missing_line(answer_text: str) -> str:
    """Remove trailing 'Missing from your notes: ...' disclaimer before checking key facts."""
    return MISSING_NOTES_LINE_RE.sub("", answer_text).strip()


def _compute_answer_metrics(rows: list[dict]) -> dict[str, float]:
    """Compute aggregate answer metrics across a subset of per-question rows."""
    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    metrics: dict[str, float] = {}

    if answerable:
        na = len(answerable)
        metrics["citation_hit"] = sum(r["citation_hit"] for r in answerable) / na
        metrics["false_abstention"] = sum(r["false_abstention"] for r in answerable) / na
        metrics["partial_rate"] = sum(r["partial"] for r in answerable) / na

        with_facts = [r for r in answerable if r.get("answer_fact_recall") is not None]
        if with_facts:
            nf = len(with_facts)
            metrics["answer_fact_recall"] = (
                sum(r["answer_fact_recall"] for r in with_facts) / nf
            )
            metrics["answer_full_coverage"] = (
                sum(r["answer_full_coverage"] for r in with_facts) / nf
            )

    if unanswerable:
        nu = len(unanswerable)
        metrics["correct_abstention"] = (
            sum(r["correct_abstention"] for r in unanswerable) / nu
        )

    return metrics


def _make_cached_generator(
    question: str,
    cache_dir: Path,
    stats: dict,
):
    """Build a per-question LLM callable backed by .cache/answers/ and shared retry/backoff."""
    def _cached_generate(prompt: str, system: str | None = None) -> str:
        context_text = _extract_context_text(prompt, question)
        key = _cache_key(rag.PROMPT_VERSION, question, context_text)
        cache_file = cache_dir / f"{key}.json"

        if cache_file.is_file():
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            stats["question_cache_hit"] = True
            stats["cache_hits"] += 1
            return cached["response"]

        # rag.generate_text reuses vlm._generate_with_retry (exponential backoff + Retry-After).
        response = rag.generate_text(prompt, system=system)
        stats["question_api_call"] = True
        stats["api_calls"] += 1

        if response:
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_payload = {
                "cache_key": key,
                "prompt_version": rag.PROMPT_VERSION,
                "question": question,
                "response": response,
            }
            cache_file.write_text(
                json.dumps(cache_payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        return response

    return _cached_generate


def evaluate_answers(
    eval_path: str | Path,
    config_name: str,
    collection_name: str = "clean",
    top_k: int = 5,
    mode: str = "dense",
    use_rerank: bool = True,
    pool: int = 20,
    use_expand: bool = True,
    dense_guard: int = 2,
    reranker_model: str = DEFAULT_RERANKER,
    rerank_max_len: int = DEFAULT_RERANK_MAX_LEN,
    sleep_seconds: float = 4.0,
    cache_dir: Path = CACHE_DIR,
    k: int | None = None,
) -> dict | None:
    """Run full rag.answer pipeline over an eval set with persistent LLM caching and metrics."""
    if sleep_seconds < 0:
        raise ValueError("sleep_seconds must be non-negative.")

    final_top_k = top_k if k is None else k
    safe_config = _sanitize_config_name(config_name)
    eval_file = Path(eval_path)
    items = retrieval_eval._validate_and_load(eval_file)

    per_question: list[dict] = []
    stats = {
        "cache_hits": 0,
        "api_calls": 0,
        "question_cache_hit": False,
        "question_api_call": False,
    }
    total = len(items)

    for idx, item in enumerate(items, start=1):
        stats["question_cache_hit"] = False
        stats["question_api_call"] = False
        cached_gen = _make_cached_generator(item["question"], cache_dir, stats)

        try:
            res = rag.answer(
                item["question"],
                collection_name=collection_name,
                top_k=final_top_k,
                mode=mode,
                use_rerank=use_rerank,
                pool=pool,
                use_expand=use_expand,
                dense_guard=dense_guard,
                reranker_model=reranker_model,
                rerank_max_len=rerank_max_len,
                generate_fn=cached_gen,
            )
        except Exception as exc:
            completed = idx - 1
            print(
                f"\nStopped cleanly at question {idx}/{total} (id={item['id']}): {exc}\n"
                f"Progress preserved in {cache_dir}: {completed}/{total} completed "
                f"(cache_hits={stats['cache_hits']}, api_calls={stats['api_calls']}).\n"
                "Re-run the same command to resume without re-running cached answers."
            )
            return None

        if stats["question_api_call"] and sleep_seconds > 0 and idx < total:
            time.sleep(sleep_seconds)

        ans_text = res["answer"]
        abstained_flag = res.get("abstained")
        abstained = _is_abstention(ans_text, abstained_flag)
        partial = 1 if "missing from your notes" in ans_text.lower() else 0
        cited_pages = [src["page"] for src in res.get("sources", [])]

        row: dict = {
            "id": item["id"],
            "question": item["question"],
            "category": item["category"],
            "answerable": item["answerable"],
            "gold_pages": item["gold_pages"],
            "top_score": round(float(res.get("top_score", 0.0)), 4),
            "abstained": abstained_flag,
            "cache_hit": stats["question_cache_hit"],
            "cited_pages": cited_pages,
            "partial": partial,
            "answer": ans_text,
        }

        key_facts = item.get("key_facts")
        if item["answerable"]:
            gold_set = set(item["gold_pages"])
            row["false_abstention"] = 1 if abstained else 0
            row["citation_hit"] = 1 if (set(cited_pages) & gold_set) else 0

            if key_facts:
                if abstained:
                    row["answer_fact_recall"] = 0.0
                    row["answer_full_coverage"] = 0
                    row["missing_facts"] = list(key_facts)
                else:
                    # Exclude "Missing from your notes:" line so un-covered items don't inflate recall.
                    supported_body = _strip_missing_line(ans_text)
                    found, missing = retrieval_eval._facts_found_count(
                        [{"text": supported_body}],
                        key_facts,
                    )
                    row["answer_fact_recall"] = round(found / len(key_facts), 4)
                    row["answer_full_coverage"] = 1 if found == len(key_facts) else 0
                    row["missing_facts"] = missing
        else:
            row["correct_abstention"] = 1 if abstained else 0

        per_question.append(row)

    answerable_rows = [r for r in per_question if r["answerable"]]
    unanswerable_rows = [r for r in per_question if not r["answerable"]]
    with_facts_rows = [r for r in answerable_rows if r.get("answer_fact_recall") is not None]
    lack_key_facts = len(answerable_rows) - len(with_facts_rows)

    overall_metrics = _compute_answer_metrics(per_question)

    by_category: dict[str, list[dict]] = defaultdict(list)
    for row in per_question:
        by_category[row["category"]].append(row)

    per_category_metrics: dict[str, dict] = {}
    for category, rows in by_category.items():
        cat_ans = [r for r in rows if r["answerable"]]
        cat_unans = [r for r in rows if not r["answerable"]]
        cat_m = _compute_answer_metrics(rows)
        per_category_metrics[category] = {
            "count": len(rows),
            "answerable_count": len(cat_ans),
            "unanswerable_count": len(cat_unans),
            **{mk: round(mv, 4) for mk, mv in cat_m.items()},
        }

    print(
        f"=== Answer Evaluation ({safe_config}, prompt={rag.PROMPT_VERSION}, "
        f"collection={collection_name}, mode={mode}, dense_guard={dense_guard}, "
        f"expand={use_expand}, rerank={use_rerank}) ==="
    )
    print(
        f"Questions evaluated: {len(per_question)} "
        f"(answerable={len(answerable_rows)}, unanswerable={len(unanswerable_rows)}, "
        f"answerable lacking key_facts={lack_key_facts}) | "
        f"Cache hits: {stats['cache_hits']} | API calls: {stats['api_calls']}"
    )

    def _fmt_opt_pct(val: float | None) -> str:
        return f"{val:.2%}" if val is not None else "n/a"

    print(
        f"AnsFactRecall: {_fmt_opt_pct(overall_metrics.get('answer_fact_recall'))} | "
        f"AnsFullCov: {_fmt_opt_pct(overall_metrics.get('answer_full_coverage'))} | "
        f"CitationHit: {_fmt_opt_pct(overall_metrics.get('citation_hit'))} | "
        f"FalseAbst: {_fmt_opt_pct(overall_metrics.get('false_abstention'))} | "
        f"PartialRate: {_fmt_opt_pct(overall_metrics.get('partial_rate'))} | "
        f"CorrectAbst (unans): {_fmt_opt_pct(overall_metrics.get('correct_abstention'))}"
    )

    print("\n=== Per-Category Breakdown ===")
    print(
        f"{'Category':<18} {'N':>3} {'AnsFRec':>8} {'AnsFCov':>8} "
        f"{'CitHit':>8} {'FalseAb':>8} {'Partial':>8} {'CorrAbst':>9}"
    )
    for category, m in per_category_metrics.items():
        def _cell(key: str, width: int = 8) -> str:
            return f"{m[key]:>{width - 1}.1%}" if key in m else f"{'-':>{width}}"

        print(
            f"{category:<18} {m['count']:>3} "
            f"{_cell('answer_fact_recall')} {_cell('answer_full_coverage')} "
            f"{_cell('citation_hit')} {_cell('false_abstention')} "
            f"{_cell('partial_rate')} {_cell('correct_abstention', 9)}"
        )

    failures = [
        r for r in answerable_rows
        if r["false_abstention"] == 1 or r.get("answer_full_coverage") == 0
    ]
    print("\n=== Answerable Failures (false_abstention == 1 or full_coverage == 0) ===")
    if not failures:
        print("  (none)")
    for fail in failures:
        frec = fail.get("answer_fact_recall")
        frec_str = f"{frec:.2%}" if frec is not None else "n/a"
        snippet = " ".join(fail["answer"].split())[:200]
        print(
            f"  id={fail['id']} ({fail['category']}) | false_abst={fail['false_abstention']} | "
            f"fact_recall={frec_str} | cit_hit={fail['citation_hit']} | {fail['question']}"
        )
        if fail.get("missing_facts"):
            missing_fmt = "; ".join(" / ".join(alts) for alts in fail["missing_facts"])
            print(f"    missing: {missing_fmt}")
        print(f"    answer[:200]: {snippet}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"answers_{safe_config}_{timestamp}.json"

    payload = {
        "config": safe_config,
        "prompt_version": rag.PROMPT_VERSION,
        "collection": collection_name,
        "mode": mode,
        "top_k": final_top_k,
        "rerank": use_rerank,
        "pool": pool if use_rerank else None,
        "reranker": reranker_model if use_rerank else None,
        "rerank_max_len": rerank_max_len if use_rerank else None,
        "dense_guard": dense_guard,
        "expand": use_expand,
        "eval_set": str(eval_file),
        "timestamp": timestamp,
        "metrics": {
            "total_questions": len(per_question),
            "answerable_count": len(answerable_rows),
            "unanswerable_count": len(unanswerable_rows),
            "answerable_with_key_facts": len(with_facts_rows),
            "answerable_without_key_facts": lack_key_facts,
            "cache_hits": stats["cache_hits"],
            "api_calls": stats["api_calls"],
            **{mk: round(mv, 4) for mk, mv in overall_metrics.items()},
            "per_category": per_category_metrics,
        },
        "results": per_question,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved answer evaluation report to {out_path}")
    return payload


def compare_answer_results(path_a: str | Path, path_b: str | Path) -> None:
    """Print a side-by-side comparison table and per-question deltas for two answer eval JSONs."""
    file_a, file_b = Path(path_a), Path(path_b)
    if not file_a.is_file():
        raise FileNotFoundError(f"Results file not found: {file_a}")
    if not file_b.is_file():
        raise FileNotFoundError(f"Results file not found: {file_b}")

    data_a = json.loads(file_a.read_text(encoding="utf-8"))
    data_b = json.loads(file_b.read_text(encoding="utf-8"))
    ma = data_a.get("metrics", {})
    mb = data_b.get("metrics", {})

    metric_specs = [
        ("AnsFactRecall", "answer_fact_recall", True),
        ("AnsFullCoverage", "answer_full_coverage", True),
        ("CitationHit", "citation_hit", True),
        ("FalseAbstention", "false_abstention", True),
        ("PartialRate", "partial_rate", True),
        ("CorrectAbst", "correct_abstention", True),
    ]

    label_a = f"{data_a.get('config', 'A')} ({file_a.name})"
    label_b = f"{data_b.get('config', 'B')} ({file_b.name})"
    print(f"=== Answer Comparison: A={label_a} vs B={label_b} ===")
    print(f"{'Metric':<18} {'A':>10} {'B':>10} {'Diff (B-A)':>12}")
    for name, key, is_pct in metric_specs:
        va = ma.get(key)
        vb = mb.get(key)
        if va is None and vb is None:
            continue
        if is_pct:
            sa = f"{va:.2%}" if va is not None else "-"
            sb = f"{vb:.2%}" if vb is not None else "-"
            sd = f"{(vb - va):+.2%}" if (va is not None and vb is not None) else "-"
        else:
            sa = f"{va}" if va is not None else "-"
            sb = f"{vb}" if vb is not None else "-"
            sd = f"{vb - va:+}" if (va is not None and vb is not None) else "-"
        print(f"{name:<18} {sa:>10} {sb:>10} {sd:>12}")

    map_a = {r["id"]: r for r in data_a.get("results", [])}
    map_b = {r["id"]: r for r in data_b.get("results", [])}

    cov_improved, cov_regressed = [], []
    abst_fixed, abst_regressed = [], []
    cit_improved, cit_regressed = [], []

    for qid, ra in map_a.items():
        rb = map_b.get(qid)
        if rb is None:
            continue
        fa, fb = ra.get("answer_full_coverage"), rb.get("answer_full_coverage")
        if fa is not None and fb is not None:
            if fb > fa:
                cov_improved.append((qid, fa, fb, rb.get("question", "")))
            elif fb < fa:
                cov_regressed.append((qid, fa, fb, rb.get("question", "")))

        aa, ab = ra.get("false_abstention"), rb.get("false_abstention")
        if aa is not None and ab is not None:
            if ab < aa:
                abst_fixed.append((qid, aa, ab, rb.get("question", "")))
            elif ab > aa:
                abst_regressed.append((qid, aa, ab, rb.get("question", "")))

        ca, cb = ra.get("citation_hit"), rb.get("citation_hit")
        if ca is not None and cb is not None:
            if cb > ca:
                cit_improved.append((qid, ca, cb, rb.get("question", "")))
            elif cb < ca:
                cit_regressed.append((qid, ca, cb, rb.get("question", "")))

    print("\n=== Per-Question Changes (A -> B) ===")
    for heading, rows in (
        ("answer_full_coverage improved", cov_improved),
        ("answer_full_coverage regressed", cov_regressed),
        ("false_abstention reduced", abst_fixed),
        ("false_abstention increased", abst_regressed),
        ("citation_hit improved", cit_improved),
        ("citation_hit regressed", cit_regressed),
    ):
        print(f"{heading} ({len(rows)}):")
        if not rows:
            print("  (none)")
        for qid, old_val, new_val, question in rows:
            print(f"  id={qid}: {old_val} -> {new_val} | {question}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate end-to-end RAG answers or compare two saved answer evaluation runs."
    )
    parser.add_argument("eval_set", nargs="?", help="Path to the evaluation JSON file.")
    parser.add_argument("--config", help="Configuration name for this evaluation run.")
    parser.add_argument(
        "--collection",
        default="clean",
        help="ChromaDB collection name (default: clean).",
    )
    parser.add_argument(
        "--mode",
        choices=list(rag.VALID_MODES),
        default="dense",
        help="Retrieval mode: dense or hybrid (default: dense).",
    )
    parser.add_argument(
        "--top-k",
        "--k",
        dest="top_k",
        type=int,
        default=5,
        help="Final core context chunk count after reranking (default: 5).",
    )
    parser.add_argument(
        "--pool",
        type=int,
        default=20,
        help="Candidate pool size for reranking (default: 20).",
    )
    parser.add_argument(
        "--dense-guard",
        type=int,
        default=2,
        help="Union reranked top-k with dense top-N chunks before expansion (default: 2).",
    )
    parser.add_argument(
        "--rerank",
        action="store_true",
        dest="rerank",
        help="Enable CrossEncoder reranking (enabled by default).",
    )
    parser.add_argument(
        "--no-rerank",
        action="store_false",
        dest="rerank",
        help="Disable CrossEncoder reranking.",
    )
    parser.add_argument(
        "--reranker",
        default=DEFAULT_RERANKER,
        help=f"CrossEncoder model name for reranking (default: {DEFAULT_RERANKER}).",
    )
    parser.add_argument(
        "--rerank-max-len",
        type=int,
        default=DEFAULT_RERANK_MAX_LEN,
        help=f"Max sequence length for CrossEncoder reranker (default: {DEFAULT_RERANK_MAX_LEN}).",
    )
    parser.add_argument(
        "--expand",
        action="store_true",
        dest="expand",
        help="Enable neighbor context expansion (enabled by default).",
    )
    parser.add_argument(
        "--no-expand",
        action="store_false",
        dest="expand",
        help="Disable neighbor context expansion.",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=4.0,
        help="Seconds to sleep after each live (uncached) LLM API call (default: 4).",
    )
    parser.add_argument(
        "--compare",
        nargs=2,
        metavar=("FILE_A", "FILE_B"),
        help="Compare two saved answer evaluation JSON files side-by-side.",
    )
    parser.set_defaults(rerank=True, expand=True)
    args = parser.parse_args()

    if args.compare:
        compare_answer_results(args.compare[0], args.compare[1])
    elif args.eval_set:
        if not args.config:
            parser.error("--config is required when evaluating an eval_set.")
        report = evaluate_answers(
            args.eval_set,
            config_name=args.config,
            collection_name=args.collection,
            top_k=args.top_k,
            mode=args.mode,
            use_rerank=args.rerank,
            pool=args.pool,
            use_expand=args.expand,
            dense_guard=args.dense_guard,
            reranker_model=args.reranker,
            rerank_max_len=args.rerank_max_len,
            sleep_seconds=args.sleep,
        )
        if report is None:
            sys.exit(1)
    else:
        parser.error("Provide an eval_set JSON path and --config, or --compare FILE_A FILE_B.")
