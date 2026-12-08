import argparse
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
import re
import statistics
import time

from context import expand_context
from hybrid import get_hybrid_index
from rerank import MODEL_NAME as DEFAULT_RERANKER, MAX_LENGTH as DEFAULT_RERANK_MAX_LEN, rerank
from store import search

REQUIRED_FIELDS = ("id", "question", "category", "answerable", "gold_pages")
RESULTS_DIR = Path(__file__).resolve().parent / "results"
EVAL_K = 10
EXPAND_TOP_K = 5
CHAR_COMPARE_TOP_K = 8
FACT_KS = (3, 5, 8, 10)
VALID_MODES = ("dense", "hybrid")


def _reranker_short_name(model_name: str) -> str:
    """Return a filesystem-safe short name for a HuggingFace/local reranker model."""
    short = model_name.rstrip("/").split("/")[-1]
    return re.sub(r'[<>:"/\\|?*\s]+', "-", short) or "reranker"


def normalize(text: str) -> str:
    """Lowercase text, turn hyphens/newlines into spaces, strip punctuation, collapse spaces."""
    cleaned = text.lower().replace("-", " ").replace("\r", " ").replace("\n", " ")
    # Remove punctuation (including underscores) while keeping letters, digits, and whitespace.
    cleaned = re.sub(r"[^\w\s]|_", "", cleaned)
    return " ".join(cleaned.split())


def _is_valid_key_facts(key_facts: object) -> bool:
    """Return True if key_facts is a list of non-empty lists of non-empty strings."""
    if not isinstance(key_facts, list):
        return False
    for alts in key_facts:
        if not isinstance(alts, list) or not alts:
            return False
        if any(not isinstance(alt, str) or not alt.strip() for alt in alts):
            return False
    return True


def _validate_and_load(eval_path: Path) -> list[dict]:
    """Load an evaluation JSON file, validate each entry, and warn on bad items."""
    if not eval_path.is_file():
        raise FileNotFoundError(f"Evaluation set not found: {eval_path}")

    raw_data = json.loads(eval_path.read_text(encoding="utf-8"))
    if not isinstance(raw_data, list):
        raise ValueError("Evaluation set JSON must be a list of question objects.")

    valid_items: list[dict] = []
    seen_ids: set = set()

    for idx, entry in enumerate(raw_data, start=1):
        if not isinstance(entry, dict):
            print(f"WARNING: Entry #{idx} is not a JSON object; skipping.")
            continue

        missing = [field for field in REQUIRED_FIELDS if field not in entry]
        if missing:
            print(f"WARNING: Entry #{idx} (id={entry.get('id')}) missing fields {missing}; skipping.")
            continue

        item_id = entry["id"]
        if item_id in seen_ids:
            print(f"WARNING: Duplicate id={item_id!r} at entry #{idx}.")
        seen_ids.add(item_id)

        question = entry["question"]
        category = entry["category"]
        answerable = entry["answerable"]
        gold_pages = entry["gold_pages"]

        if not isinstance(question, str) or not question.strip():
            print(f"WARNING: Entry id={item_id} has invalid/empty question; skipping.")
            continue
        if not isinstance(category, str) or not category.strip():
            print(f"WARNING: Entry id={item_id} has invalid/empty category; skipping.")
            continue
        if not isinstance(answerable, bool):
            print(f"WARNING: Entry id={item_id} has non-boolean answerable={answerable!r}; skipping.")
            continue
        if not isinstance(gold_pages, list) or any(
            isinstance(p, bool) or not isinstance(p, int) for p in gold_pages
        ):
            print(f"WARNING: Entry id={item_id} has invalid gold_pages={gold_pages!r}; skipping.")
            continue
        if answerable and not gold_pages:
            print(f"WARNING: Answerable entry id={item_id} has empty gold_pages; skipping.")
            continue
        if not answerable and gold_pages:
            print(f"WARNING: Unanswerable entry id={item_id} has non-empty gold_pages={gold_pages}; skipping.")
            continue
        if "key_facts" in entry and entry["key_facts"] is not None:
            if not _is_valid_key_facts(entry["key_facts"]):
                print(f"WARNING: Entry id={item_id} has invalid key_facts; skipping.")
                continue

        valid_items.append(entry)

    return valid_items


def _facts_found_count(hits: list[dict], key_facts: list[list[str]]) -> tuple[int, list[list[str]]]:
    """Count how many key_facts match in concatenated normalized hit texts."""
    concat_norm = " ".join(normalize(h["text"]) for h in hits)
    found = 0
    missing: list[list[str]] = []
    for alts in key_facts:
        matched = any(
            norm_alt and norm_alt in concat_norm
            for norm_alt in (normalize(alt) for alt in alts)
        )
        if matched:
            found += 1
        else:
            missing.append(alts)
    return found, missing


def _score_key_facts(hits: list[dict], key_facts: list[list[str]]) -> dict:
    """Compute fact_recall@k, full_coverage@k for k in (3, 5, 10), and missing facts at k=5."""
    fact_recall: dict[int, float] = {}
    full_coverage: dict[int, int] = {}
    missing_at_5: list[list[str]] = []

    for k in FACT_KS:
        found, missing_here = _facts_found_count(hits[:k], key_facts)
        fact_recall[k] = found / len(key_facts)
        full_coverage[k] = 1 if found == len(key_facts) else 0
        if k == 5:
            missing_at_5 = missing_here

    return {
        "fact_recall": fact_recall,
        "full_coverage": full_coverage,
        "missing_facts_at_5": missing_at_5,
    }


def _compute_retrieval_metrics(answerable_rows: list[dict]) -> dict[str, float]:
    """Compute Hit@1..10, MRR, key-fact means, pool recall, and expanded context metrics."""
    n = len(answerable_rows)
    if n == 0:
        return {"hit_at_1": 0.0, "hit_at_3": 0.0, "hit_at_5": 0.0, "hit_at_10": 0.0, "mrr": 0.0}

    def hit_rate(k: int) -> float:
        return sum(1 for r in answerable_rows if r["rank"] is not None and r["rank"] <= k) / n

    mrr = sum((1.0 / r["rank"]) if r["rank"] is not None else 0.0 for r in answerable_rows) / n
    metrics: dict[str, float] = {
        "hit_at_1": hit_rate(1),
        "hit_at_3": hit_rate(3),
        "hit_at_5": hit_rate(5),
        "hit_at_10": hit_rate(10),
        "mrr": mrr,
    }

    with_facts = [r for r in answerable_rows if r.get("fact_recall_at_3") is not None]
    if with_facts:
        nf = len(with_facts)
        for k in FACT_KS:
            metrics[f"fact_recall_at_{k}"] = sum(r[f"fact_recall_at_{k}"] for r in with_facts) / nf
            metrics[f"full_coverage_at_{k}"] = sum(r[f"full_coverage_at_{k}"] for r in with_facts) / nf

    with_exp_facts = [r for r in answerable_rows if r.get("expanded_fact_recall") is not None]
    if with_exp_facts:
        ne = len(with_exp_facts)
        metrics["expanded_fact_recall"] = sum(r["expanded_fact_recall"] for r in with_exp_facts) / ne
        metrics["expanded_full_coverage"] = sum(r["expanded_full_coverage"] for r in with_exp_facts) / ne

    with_pool_hit = [r for r in answerable_rows if r.get("pool_hit") is not None]
    if with_pool_hit:
        metrics["pool_hit"] = sum(r["pool_hit"] for r in with_pool_hit) / len(with_pool_hit)

    with_pool_cov = [r for r in answerable_rows if r.get("pool_full_coverage") is not None]
    if with_pool_cov:
        metrics["pool_full_coverage"] = (
            sum(r["pool_full_coverage"] for r in with_pool_cov) / len(with_pool_cov)
        )

    return metrics


def _run_threshold_sweep(
    answerable_rows: list[dict],
    unanswerable_rows: list[dict],
) -> tuple[list[dict], dict | None]:
    """Sweep thresholds 0.40..0.80 step 0.02 and find the best balanced accuracy."""
    thresholds = [round(0.40 + i * 0.02, 2) for i in range(21)]
    n_ans = len(answerable_rows)
    n_unans = len(unanswerable_rows)

    sweep: list[dict] = []
    best_row: dict | None = None

    for thresh in thresholds:
        wrongly_abstained = sum(1 for r in answerable_rows if r["top_score"] < thresh)
        correctly_abstained = sum(1 for r in unanswerable_rows if r["top_score"] < thresh)

        wrongly_abstained_pct = (wrongly_abstained / n_ans * 100.0) if n_ans else 0.0
        correctly_abstained_pct = (correctly_abstained / n_unans * 100.0) if n_unans else 0.0

        tpr = (1.0 - wrongly_abstained / n_ans) if n_ans else None
        tnr = (correctly_abstained / n_unans) if n_unans else None
        if tpr is not None and tnr is not None:
            balanced_acc = (tpr + tnr) / 2.0
        else:
            balanced_acc = tpr if tpr is not None else (tnr if tnr is not None else 0.0)

        row = {
            "threshold": thresh,
            "wrongly_abstained_pct": round(wrongly_abstained_pct, 2),
            "correctly_abstained_pct": round(correctly_abstained_pct, 2),
            "balanced_accuracy": round(balanced_acc, 4),
        }
        sweep.append(row)

        if best_row is None or row["balanced_accuracy"] > best_row["balanced_accuracy"]:
            best_row = row

    return sweep, best_row


def evaluate(
    eval_path: str | Path,
    collection_name: str = "naive",
    mode: str = "dense",
    use_rerank: bool = False,
    pool: int = 30,
    use_expand: bool = False,
    reranker_model: str = DEFAULT_RERANKER,
    rerank_max_len: int = DEFAULT_RERANK_MAX_LEN,
) -> dict:
    """Evaluate retrieval quality, optional reranking, context expansion, and abstention."""
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown mode: {mode!r}")
    if pool <= 0:
        raise ValueError("pool must be a positive integer.")
    if rerank_max_len <= 0:
        raise ValueError("rerank_max_len must be a positive integer.")

    eval_file = Path(eval_path)
    items = _validate_and_load(eval_file)
    hybrid_index = get_hybrid_index(collection_name) if mode == "hybrid" else None
    fetch_k = pool if use_rerank else EVAL_K
    reranker_short = _reranker_short_name(reranker_model) if use_rerank else None

    per_question: list[dict] = []
    query_times: list[float] = []

    for item in items:
        t_start = time.perf_counter()

        if mode == "hybrid":
            rrf_pool = max(30, fetch_k)
            candidates, top_dense = hybrid_index.search(item["question"], k=fetch_k, pool=rrf_pool)
            top_score = float(top_dense)
        else:
            candidates = search(item["question"], collection_name, k=fetch_k)
            top_score = float(candidates[0]["score"]) if candidates else 0.0

        pool_hit: int | None = None
        pool_full_cov: int | None = None
        key_facts = item.get("key_facts")

        if use_rerank:
            if item["answerable"]:
                gold_set = set(item["gold_pages"])
                pool_hit = 1 if any(h["page"] in gold_set for h in candidates) else 0
                if key_facts:
                    pool_found, _ = _facts_found_count(candidates, key_facts)
                    pool_full_cov = 1 if pool_found == len(key_facts) else 0
            hits = rerank(
                item["question"],
                candidates,
                top_k=EVAL_K,
                model_name=reranker_model,
                max_length=rerank_max_len,
            )
        else:
            hits = candidates[:EVAL_K]

        expanded_chunks: list[dict] | None = None
        if use_expand:
            expanded_chunks = expand_context(hits[:EXPAND_TOP_K], collection_name)

        query_times.append(time.perf_counter() - t_start)
        top_5_pages = [h["page"] for h in hits[:5]]

        rank: int | None = None
        if item["answerable"]:
            gold_set = set(item["gold_pages"])
            rank = next(
                (i for i, h in enumerate(hits, start=1) if h["page"] in gold_set),
                None,
            )

        unexpanded_chars = sum(len(h["text"]) for h in hits[:EXPAND_TOP_K])
        unexpanded_chars_8 = sum(len(h["text"]) for h in hits[:CHAR_COMPARE_TOP_K])
        row: dict = {
            "id": item["id"],
            "question": item["question"],
            "category": item["category"],
            "answerable": item["answerable"],
            "gold_pages": item["gold_pages"],
            "rank": rank,
            "top_score": round(top_score, 4),
            "top_5_pages": top_5_pages,
            "unexpanded_chars_at_5": unexpanded_chars,
            "unexpanded_chars_at_8": unexpanded_chars_8,
        }
        if use_rerank and item["answerable"]:
            row["pool_hit"] = pool_hit
            if pool_full_cov is not None:
                row["pool_full_coverage"] = pool_full_cov

        if use_expand and expanded_chunks is not None:
            row["expanded_chars"] = sum(len(c["text"]) for c in expanded_chunks)

        if item["answerable"] and key_facts:
            fact_scores = _score_key_facts(hits, key_facts)
            for k in FACT_KS:
                row[f"fact_recall_at_{k}"] = round(fact_scores["fact_recall"][k], 4)
                row[f"full_coverage_at_{k}"] = fact_scores["full_coverage"][k]
            row["missing_facts_at_5"] = fact_scores["missing_facts_at_5"]

            if use_expand and expanded_chunks is not None:
                exp_found, _ = _facts_found_count(expanded_chunks, key_facts)
                row["expanded_fact_recall"] = round(exp_found / len(key_facts), 4)
                row["expanded_full_coverage"] = 1 if exp_found == len(key_facts) else 0

        per_question.append(row)

    answerable_rows = [r for r in per_question if r["answerable"]]
    unanswerable_rows = [r for r in per_question if not r["answerable"]]
    overall_metrics = _compute_retrieval_metrics(answerable_rows)

    with_facts_rows = [r for r in answerable_rows if r.get("fact_recall_at_3") is not None]
    lack_key_facts_count = len(answerable_rows) - len(with_facts_rows)

    # Exclude first query (warm-up) from average when more than one query ran.
    if len(query_times) > 1:
        avg_sec_per_query = sum(query_times[1:]) / (len(query_times) - 1)
    elif len(query_times) == 1:
        avg_sec_per_query = query_times[0]
    else:
        avg_sec_per_query = 0.0
    median_sec_per_query = statistics.median(query_times) if query_times else 0.0

    avg_unexpanded_chars = (
        sum(r["unexpanded_chars_at_5"] for r in per_question) / len(per_question)
        if per_question
        else 0.0
    )
    avg_unexpanded_chars_8 = (
        sum(r["unexpanded_chars_at_8"] for r in per_question) / len(per_question)
        if per_question
        else 0.0
    )
    avg_expanded_chars = (
        sum(r["expanded_chars"] for r in per_question) / len(per_question)
        if (use_expand and per_question)
        else None
    )

    by_category: dict[str, list[dict]] = defaultdict(list)
    for row in per_question:
        by_category[row["category"]].append(row)

    per_category_metrics: dict[str, dict] = {}
    for category, rows in by_category.items():
        ans_cat = [r for r in rows if r["answerable"]]
        cat_metrics = _compute_retrieval_metrics(ans_cat) if ans_cat else None
        cat_entry: dict = {
            "count": len(rows),
            "answerable_count": len(ans_cat),
            "avg_top_score": round(sum(r["top_score"] for r in rows) / len(rows), 4),
            "avg_unexpanded_chars_at_5": round(
                sum(r["unexpanded_chars_at_5"] for r in rows) / len(rows), 1
            ),
            "avg_unexpanded_chars_at_8": round(
                sum(r["unexpanded_chars_at_8"] for r in rows) / len(rows), 1
            ),
            **({k: round(v, 4) for k, v in cat_metrics.items()} if cat_metrics else {}),
        }
        if use_expand:
            cat_entry["avg_expanded_chars"] = round(
                sum(r["expanded_chars"] for r in rows) / len(rows), 1
            )
        per_category_metrics[category] = cat_entry

    failures = [r for r in answerable_rows if r["rank"] is None or r["rank"] > 5]
    missing_cov_5 = [r for r in with_facts_rows if r["full_coverage_at_5"] == 0]
    sweep, best_threshold = _run_threshold_sweep(answerable_rows, unanswerable_rows)

    rerank_tag = f"rerank{pool}" if use_rerank else ""
    max_len_tag = (
        f"max{rerank_max_len}"
        if use_rerank and rerank_max_len != DEFAULT_RERANK_MAX_LEN
        else ""
    )
    expand_tag = "expand" if use_expand else ""
    header_parts = [collection_name, f"mode={mode}"]
    for tag in (rerank_tag, reranker_short or "", max_len_tag, expand_tag):
        if tag:
            header_parts.append(tag)

    print(f"=== Retrieval Evaluation ({', '.join(header_parts)}) ===")
    print(
        f"Questions evaluated: {len(per_question)} "
        f"(answerable={len(answerable_rows)}, unanswerable={len(unanswerable_rows)}, "
        f"answerable lacking key_facts={lack_key_facts_count}) | "
        f"Avg time/query (excl. warmup): {avg_sec_per_query:.4f}s | "
        f"Median time/query: {median_sec_per_query:.4f}s"
    )
    print(
        f"Hit@1: {overall_metrics['hit_at_1']:.2%} | "
        f"Hit@3: {overall_metrics['hit_at_3']:.2%} | "
        f"Hit@5: {overall_metrics['hit_at_5']:.2%} | "
        f"Hit@10: {overall_metrics['hit_at_10']:.2%} | "
        f"MRR: {overall_metrics['mrr']:.4f}"
    )
    if use_rerank and "pool_hit" in overall_metrics:
        pool_cov_str = (
            f" | Pool@{pool} FullCov: {overall_metrics['pool_full_coverage']:.2%}"
            if "pool_full_coverage" in overall_metrics
            else ""
        )
        print(f"Pool@{pool} Recall (Hit): {overall_metrics['pool_hit']:.2%}{pool_cov_str}")

    if with_facts_rows:
        print(
            f"FactRecall@3: {overall_metrics['fact_recall_at_3']:.2%} | "
            f"FactRecall@5: {overall_metrics['fact_recall_at_5']:.2%} | "
            f"FactRecall@8: {overall_metrics['fact_recall_at_8']:.2%} | "
            f"FactRecall@10: {overall_metrics['fact_recall_at_10']:.2%}"
        )
        print(
            f"FullCov@3: {overall_metrics['full_coverage_at_3']:.2%} | "
            f"FullCov@5: {overall_metrics['full_coverage_at_5']:.2%} | "
            f"FullCov@8: {overall_metrics['full_coverage_at_8']:.2%} | "
            f"FullCov@10: {overall_metrics['full_coverage_at_10']:.2%}"
        )
    if use_expand and avg_expanded_chars is not None:
        exp_frec = overall_metrics.get("expanded_fact_recall")
        exp_fcov = overall_metrics.get("expanded_full_coverage")
        if exp_frec is not None and exp_fcov is not None:
            print(
                f"Context Expansion (top-5 / top-8 / expanded): "
                f"FactRecall {overall_metrics['fact_recall_at_5']:.2%} / "
                f"{overall_metrics['fact_recall_at_8']:.2%} / {exp_frec:.2%} | "
                f"FullCov {overall_metrics['full_coverage_at_5']:.2%} / "
                f"{overall_metrics['full_coverage_at_8']:.2%} / {exp_fcov:.2%} | "
                f"Avg Chars {avg_unexpanded_chars:.1f} / {avg_unexpanded_chars_8:.1f} / {avg_expanded_chars:.1f}"
            )
        else:
            print(
                f"Avg Context Chars: top-5={avg_unexpanded_chars:.1f} | "
                f"top-8={avg_unexpanded_chars_8:.1f} | expanded={avg_expanded_chars:.1f}"
            )
    else:
        print(
            f"Avg Context Chars: top-5={avg_unexpanded_chars:.1f} | "
            f"top-8={avg_unexpanded_chars_8:.1f}"
        )

    print("\n=== Per-Category Breakdown ===")
    cols = ["Category", "N"]
    if use_rerank:
        cols.extend(["PoolHit", "PoolFCov"])
    cols.extend(["Hit@1", "Hit@3", "Hit@5", "Hit@10", "MRR", "FRec@5", "FRec@8"])
    if use_expand:
        cols.append("ExpFRec")
    cols.extend(["FCov@5", "FCov@8"])
    if use_expand:
        cols.append("ExpFCov")
    cols.extend(["Chars5", "Chars8"])
    if use_expand:
        cols.append("ExpChrs")
    cols.append("AvgScore")
    header_line = (
        f"{cols[0]:<18} {cols[1]:>3} "
        + " ".join(f"{c:>8}" for c in cols[2:])
    )
    print(header_line)

    for category, m in per_category_metrics.items():
        parts = [f"{category:<18}", f"{m['count']:>3}"]
        if m["answerable_count"] > 0:
            if use_rerank:
                parts.append(f"{m['pool_hit']:>7.1%}" if "pool_hit" in m else f"{'-':>8}")
                parts.append(f"{m['pool_full_coverage']:>7.1%}" if "pool_full_coverage" in m else f"{'-':>8}")
            parts.extend([
                f"{m['hit_at_1']:>7.1%}",
                f"{m['hit_at_3']:>7.1%}",
                f"{m['hit_at_5']:>7.1%}",
                f"{m['hit_at_10']:>7.1%}",
                f"{m['mrr']:>8.4f}",
                f"{m['fact_recall_at_5']:>7.1%}" if "fact_recall_at_5" in m else f"{'-':>8}",
                f"{m['fact_recall_at_8']:>7.1%}" if "fact_recall_at_8" in m else f"{'-':>8}",
            ])
            if use_expand:
                parts.append(f"{m['expanded_fact_recall']:>7.1%}" if "expanded_fact_recall" in m else f"{'-':>8}")
            parts.extend([
                f"{m['full_coverage_at_5']:>7.1%}" if "full_coverage_at_5" in m else f"{'-':>8}",
                f"{m['full_coverage_at_8']:>7.1%}" if "full_coverage_at_8" in m else f"{'-':>8}",
            ])
            if use_expand:
                parts.append(f"{m['expanded_full_coverage']:>7.1%}" if "expanded_full_coverage" in m else f"{'-':>8}")
            parts.extend([
                f"{m['avg_unexpanded_chars_at_5']:>8.0f}",
                f"{m['avg_unexpanded_chars_at_8']:>8.0f}",
            ])
            if use_expand:
                parts.append(f"{m['avg_expanded_chars']:>8.0f}")
            parts.append(f"{m['avg_top_score']:>8.4f}")
        else:
            if use_rerank:
                parts.extend([f"{'-':>8}", f"{'-':>8}"])
            parts.extend([f"{'-':>8}"] * 7)
            if use_expand:
                parts.append(f"{'-':>8}")
            parts.extend([f"{'-':>8}"] * 2)
            if use_expand:
                parts.append(f"{'-':>8}")
            parts.extend([
                f"{m['avg_unexpanded_chars_at_5']:>8.0f}",
                f"{m['avg_unexpanded_chars_at_8']:>8.0f}",
            ])
            if use_expand:
                parts.append(f"{m['avg_expanded_chars']:>8.0f}")
            parts.append(f"{m['avg_top_score']:>8.4f}")
        print(" ".join(parts))

    if with_facts_rows:
        print("\n=== Per-Category Key-Fact Metrics (@3 / @5 / @8 / @10) ===")
        print(
            f"{'Category':<18} {'FRec@3':>7} {'FRec@5':>7} {'FRec@8':>7} {'FRec@10':>8} "
            f"{'FCov@3':>7} {'FCov@5':>7} {'FCov@8':>7} {'FCov@10':>8}"
        )
        for category, m in per_category_metrics.items():
            if "fact_recall_at_3" in m:
                print(
                    f"{category:<18} "
                    f"{m['fact_recall_at_3']:>6.1%} {m['fact_recall_at_5']:>6.1%} "
                    f"{m['fact_recall_at_8']:>6.1%} {m['fact_recall_at_10']:>7.1%} "
                    f"{m['full_coverage_at_3']:>6.1%} {m['full_coverage_at_5']:>6.1%} "
                    f"{m['full_coverage_at_8']:>6.1%} {m['full_coverage_at_10']:>7.1%}"
                )

    print("\n=== Failures (rank None or > 5) ===")
    if not failures:
        print("  (none)")
    for fail in failures:
        print(
            f"  id={fail['id']} | rank={fail['rank']} | top_score={fail['top_score']:.4f} | "
            f"{fail['question']}"
        )

    print("\n=== Incomplete Key-Fact Coverage at k=5 (full_coverage@5 == 0) ===")
    if not missing_cov_5:
        print("  (none)")
    for row in missing_cov_5:
        missing_fmt = "; ".join(" / ".join(alts) for alts in row["missing_facts_at_5"])
        print(
            f"  id={row['id']} | fact_recall@5={row['fact_recall_at_5']:.2%} | "
            f"{row['question']}\n    missing: {missing_fmt}"
        )

    print("\n=== Threshold Sweep (0.40 - 0.80) ===")
    print(f"{'Thresh':>6} {'Ans Wrongly Abst%':>18} {'Unans Correctly Abst%':>22} {'BalAcc':>8}")
    for row in sweep:
        print(
            f"{row['threshold']:>6.2f} "
            f"{row['wrongly_abstained_pct']:>17.1f}% "
            f"{row['correctly_abstained_pct']:>21.1f}% "
            f"{row['balanced_accuracy']:>8.4f}"
        )
    if best_threshold is not None:
        tied = [
            r["threshold"]
            for r in sweep
            if r["balanced_accuracy"] == best_threshold["balanced_accuracy"]
        ]
        print(
            f"\nBest balanced accuracy: {best_threshold['balanced_accuracy']:.4f} "
            f"at threshold={best_threshold['threshold']:.2f} "
            f"(tied thresholds: {', '.join(f'{t:.2f}' for t in tied)})"
        )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    name_parts = [collection_name, mode]
    for tag in (rerank_tag, reranker_short or "", max_len_tag, expand_tag):
        if tag:
            name_parts.append(tag)
    name_parts.append(timestamp)
    out_path = RESULTS_DIR / ("_".join(name_parts) + ".json")

    metrics_payload: dict = {
        "total_questions": len(per_question),
        "answerable_count": len(answerable_rows),
        "unanswerable_count": len(unanswerable_rows),
        "answerable_with_key_facts": len(with_facts_rows),
        "answerable_without_key_facts": lack_key_facts_count,
        "avg_seconds_per_query": round(avg_sec_per_query, 4),
        "median_seconds_per_query": round(median_sec_per_query, 4),
        "avg_unexpanded_chars_at_5": round(avg_unexpanded_chars, 1),
        "avg_unexpanded_chars_at_8": round(avg_unexpanded_chars_8, 1),
        **({
            "avg_expanded_chars": round(avg_expanded_chars, 1)
        } if avg_expanded_chars is not None else {}),
        **{k: round(v, 4) for k, v in overall_metrics.items()},
        "per_category": per_category_metrics,
        "best_threshold": best_threshold,
        "threshold_sweep": sweep,
    }

    payload = {
        "collection": collection_name,
        "mode": mode,
        "rerank": use_rerank,
        "pool": pool if use_rerank else None,
        "reranker": reranker_model if use_rerank else None,
        "reranker_short": reranker_short,
        "rerank_max_len": rerank_max_len if use_rerank else None,
        "expand": use_expand,
        "eval_set": str(eval_file),
        "timestamp": timestamp,
        "metrics": metrics_payload,
        "results": per_question,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved evaluation report to {out_path}")
    return payload


def _rank_sort_key(rank: int | None) -> float:
    """Convert rank to sortable numeric value where None is worse than any integer rank."""
    return float(rank) if rank is not None else float("inf")


def compare_results(path_a: str | Path, path_b: str | Path) -> None:
    """Print a side-by-side table comparing metrics and per-question changes between two runs."""
    file_a, file_b = Path(path_a), Path(path_b)
    if not file_a.is_file():
        raise FileNotFoundError(f"Results file not found: {file_a}")
    if not file_b.is_file():
        raise FileNotFoundError(f"Results file not found: {file_b}")

    data_a = json.loads(file_a.read_text(encoding="utf-8"))
    data_b = json.loads(file_b.read_text(encoding="utf-8"))
    ma = data_a.get("metrics", {})
    mb = data_b.get("metrics", {})

    def _get_metric(m: dict, key: str) -> float | None:
        if key == "best_bal_acc":
            return (m.get("best_threshold") or {}).get("balanced_accuracy")
        if key == "best_threshold":
            return (m.get("best_threshold") or {}).get("threshold")
        return m.get(key)

    metric_specs = [
        ("Hit@1", "hit_at_1", True),
        ("Hit@3", "hit_at_3", True),
        ("Hit@5", "hit_at_5", True),
        ("Hit@10", "hit_at_10", True),
        ("MRR", "mrr", False),
        ("FactRecall@3", "fact_recall_at_3", True),
        ("FactRecall@5", "fact_recall_at_5", True),
        ("FactRecall@8", "fact_recall_at_8", True),
        ("FactRecall@10", "fact_recall_at_10", True),
        ("FullCoverage@3", "full_coverage_at_3", True),
        ("FullCoverage@5", "full_coverage_at_5", True),
        ("FullCoverage@8", "full_coverage_at_8", True),
        ("FullCoverage@10", "full_coverage_at_10", True),
        ("ExpandedFactRec", "expanded_fact_recall", True),
        ("ExpandedFullCov", "expanded_full_coverage", True),
        ("PoolHit", "pool_hit", True),
        ("PoolFullCoverage", "pool_full_coverage", True),
        ("AvgUnexpChars5", "avg_unexpanded_chars_at_5", False),
        ("AvgUnexpChars8", "avg_unexpanded_chars_at_8", False),
        ("AvgExpChars", "avg_expanded_chars", False),
        ("AvgSec/Query", "avg_seconds_per_query", False),
        ("MedianSec/Query", "median_seconds_per_query", False),
        ("Best BalAcc", "best_bal_acc", False),
        ("Best Threshold", "best_threshold", False),
    ]

    def _format_run_label(data: dict, file_path: Path, default_col: str) -> str:
        parts = [data.get("collection", default_col), data.get("mode", "dense")]
        if data.get("rerank") and data.get("pool"):
            parts.append(f"rerank{data['pool']}")
            if data.get("reranker_short"):
                parts.append(data["reranker_short"])
            elif data.get("reranker"):
                parts.append(_reranker_short_name(data["reranker"]))
        if data.get("expand"):
            parts.append("expand")
        return f"{'/'.join(parts)} ({file_path.name})"

    label_a = _format_run_label(data_a, file_a, "A")
    label_b = _format_run_label(data_b, file_b, "B")
    print(f"=== Comparison: A={label_a} vs B={label_b} ===")
    print(f"{'Metric':<18} {'A':>10} {'B':>10} {'Diff (B-A)':>12}")
    for name, key, is_pct in metric_specs:
        va = _get_metric(ma, key)
        vb = _get_metric(mb, key)
        if va is None and vb is None:
            continue
        if is_pct:
            sa = f"{va:.2%}" if va is not None else "-"
            sb = f"{vb:.2%}" if vb is not None else "-"
            sd = f"{(vb - va):+.2%}" if (va is not None and vb is not None) else "-"
        else:
            sa = f"{va:.4f}" if va is not None else "-"
            sb = f"{vb:.4f}" if vb is not None else "-"
            sd = f"{(vb - va):+.4f}" if (va is not None and vb is not None) else "-"
        print(f"{name:<18} {sa:>10} {sb:>10} {sd:>12}")

    map_a = {r["id"]: r for r in data_a.get("results", [])}
    map_b = {r["id"]: r for r in data_b.get("results", [])}
    rank_improved, rank_regressed = [], []
    cov_improved, cov_regressed = [], []

    for qid, ra in map_a.items():
        rb = map_b.get(qid)
        if rb is None:
            continue
        if ra.get("answerable") and rb.get("answerable"):
            ka, kb = _rank_sort_key(ra.get("rank")), _rank_sort_key(rb.get("rank"))
            if kb < ka:
                rank_improved.append((qid, ra.get("rank"), rb.get("rank"), rb.get("question", "")))
            elif kb > ka:
                rank_regressed.append((qid, ra.get("rank"), rb.get("rank"), rb.get("question", "")))

        fa, fb = ra.get("full_coverage_at_5"), rb.get("full_coverage_at_5")
        if fa is not None and fb is not None:
            if fb > fa:
                cov_improved.append((qid, fa, fb, rb.get("question", "")))
            elif fb < fa:
                cov_regressed.append((qid, fa, fb, rb.get("question", "")))

    print("\n=== Per-Question Changes (A -> B) ===")
    for heading, rows in (
        ("Rank improved", rank_improved),
        ("Rank regressed", rank_regressed),
        ("full_coverage@5 improved", cov_improved),
        ("full_coverage@5 regressed", cov_regressed),
    ):
        print(f"{heading} ({len(rows)}):")
        if not rows:
            print("  (none)")
        for qid, old_val, new_val, question in rows:
            print(f"  id={qid}: {old_val} -> {new_val} | {question}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate retrieval performance or compare two saved evaluation runs."
    )
    parser.add_argument("eval_set", nargs="?", help="Path to the evaluation JSON file.")
    parser.add_argument(
        "--collection",
        default="naive",
        help="ChromaDB collection name to evaluate (default: naive).",
    )
    parser.add_argument(
        "--mode",
        choices=list(VALID_MODES),
        default="dense",
        help="Retrieval mode: dense or hybrid (default: dense).",
    )
    parser.add_argument(
        "--rerank",
        action="store_true",
        help="Enable CrossEncoder reranking over the top --pool candidates.",
    )
    parser.add_argument(
        "--pool",
        type=int,
        default=30,
        help="Number of initial candidates to retrieve when --rerank is enabled (default: 30).",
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
        help=f"Max sequence length for the CrossEncoder reranker (default: {DEFAULT_RERANK_MAX_LEN}).",
    )
    parser.add_argument(
        "--expand",
        action="store_true",
        help="Expand the top 5 chunks with adjacent neighbor chunks before scoring context.",
    )
    parser.add_argument(
        "--compare",
        nargs=2,
        metavar=("FILE_A", "FILE_B"),
        help="Compare two saved evaluation result JSON files side-by-side.",
    )
    args = parser.parse_args()

    if args.compare:
        compare_results(args.compare[0], args.compare[1])
    elif args.eval_set:
        evaluate(
            args.eval_set,
            collection_name=args.collection,
            mode=args.mode,
            use_rerank=args.rerank,
            pool=args.pool,
            use_expand=args.expand,
            reranker_model=args.reranker,
            rerank_max_len=args.rerank_max_len,
        )
    else:
        parser.error("Provide an eval_set JSON path or --compare FILE_A FILE_B.")
