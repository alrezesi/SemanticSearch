"""Evaluate one embedding model on the labelled queries.

Writes reports/evaluation.md and reports/evaluation.json with the per-query
top five, Recall@5, MRR@5, timings and the keyword baseline for comparison.

    python experiments/evaluate.py
    python experiments/evaluate.py --model sentence-transformers/all-mpnet-base-v2
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.embeddings import DEFAULT_MODEL  # noqa: E402
from src.metrics import evaluate_run, load_queries  # noqa: E402
from src.search import DEFAULT_TOP_K, SemanticSearch, lexical_ranker  # noqa: E402

REPORTS_DIR = PROJECT_ROOT / "reports"


def evaluate(service: SemanticSearch, top_k: int):
    """Run every labelled query once and keep the results for the tables."""
    queries = load_queries()
    results = {}

    def rank(query: str, k: int) -> list[str]:
        result = service.search(query, k)
        results[query] = result
        return result.ids

    semantic = evaluate_run(service.model_name, queries, rank, k=top_k)
    lexical = evaluate_run("lexical-baseline", queries, lexical_ranker(service.documents), k=top_k)
    return semantic, lexical, results


def per_query_table(semantic, results, top_k: int) -> list[str]:
    lines = [
        f"| # | Query | Expected | Top {top_k} results (score) | First relevant | Recall@{top_k} | RR@{top_k} |",
        "|---|---|---|---|---|---|---|",
    ]
    for outcome in semantic.outcomes:
        hits = " ; ".join(
            f"{hit.document.id} ({hit.score:.3f})" for hit in results[outcome.query].hits
        )
        first = outcome.first_relevant_rank
        lines.append(
            f"| {outcome.query_id} | {outcome.query} | {', '.join(outcome.relevant)} | "
            f"{hits} | {'miss' if first is None else first} | "
            f"{outcome.recall:.2f} | {outcome.reciprocal_rank:.2f} |"
        )
    return lines


def timing_summary(results) -> dict[str, float]:
    embeds = sorted(result.embed_ms for result in results.values())
    totals = sorted(result.latency_ms for result in results.values())
    searches = sorted(result.search_ms for result in results.values())

    def median(values: list[float]) -> float:
        return round(values[len(values) // 2], 3) if values else 0.0

    return {
        "query_embed_ms_median": median(embeds),
        "query_embed_ms_max": round(embeds[-1], 3) if embeds else 0.0,
        "vector_compare_ms_median": median(searches),
        "total_query_ms_median": median(totals),
        "total_query_ms_max": round(totals[-1], 3) if totals else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Sentence Transformers model name")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="results per query")
    args = parser.parse_args()

    started = time.perf_counter()
    service = SemanticSearch(model_name=args.model)
    startup_seconds = time.perf_counter() - started

    semantic, lexical, results = evaluate(service, args.top_k)
    timings = timing_summary(results)
    reports_dir = REPORTS_DIR
    reports_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "model": service.model_name,
        "top_k": args.top_k,
        "documents": service.index_size,
        "dimension": service.index_dimension,
        "document_encode_seconds": round(service.index_build_seconds, 3),
        "index_loaded_from_cache": service.index_loaded_from_cache,
        "startup_seconds": round(startup_seconds, 3),
        "timings": timings,
        "semantic": semantic.to_dict(),
        "lexical": lexical.to_dict(),
        "lexical_recall_at_k": round(lexical.recall_at_k, 4),
        "lexical_mrr_at_k": round(lexical.mrr_at_k, 4),
        "queries_semantic_better": sum(
            1
            for semantic_outcome, lexical_outcome in zip(semantic.outcomes, lexical.outcomes)
            if semantic_outcome.reciprocal_rank > lexical_outcome.reciprocal_rank
        ),
        "queries_lexical_better": sum(
            1
            for semantic_outcome, lexical_outcome in zip(semantic.outcomes, lexical.outcomes)
            if lexical_outcome.reciprocal_rank > semantic_outcome.reciprocal_rank
        ),
    }
    (reports_dir / "evaluation.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = [
        "# Evaluation report",
        "",
        f"- Model: `{service.model_name}` ({service.index_dimension} dimensions)",
        f"- Documents: {service.index_size}",
        f"- Labelled queries: {len(semantic.outcomes)}",
        f"- k: {args.top_k}",
        f"- Document encoding: {service.index_build_seconds:.2f} s "
        f"({'loaded from cache' if service.index_loaded_from_cache else 'built in this run'})",
        f"- Query embedding: {timings['query_embed_ms_median']} ms median",
        f"- Vector comparison: {timings['vector_compare_ms_median']} ms median",
        f"- Total query latency: {timings['total_query_ms_median']} ms median",
        "",
        "## Summary",
        "",
        "| System | Recall@5 | MRR@5 | Queries with a hit |",
        "|---|---|---|---|",
        f"| Semantic ({service.model_name.split('/')[-1]}) | {semantic.recall_at_k:.4f} | "
        f"{semantic.mrr_at_k:.4f} | {len(semantic.outcomes) - len(semantic.misses)}/{len(semantic.outcomes)} |",
        f"| Keyword baseline | {lexical.recall_at_k:.4f} | {lexical.mrr_at_k:.4f} | "
        f"{len(lexical.outcomes) - len(lexical.misses)}/{len(lexical.outcomes)} |",
        "",
        f"Semantic ranked better on {payload['queries_semantic_better']} queries, "
        f"keyword search on {payload['queries_lexical_better']}.",
        "",
        "## Per query results",
        "",
        *per_query_table(semantic, results, args.top_k),
        "",
        "## Misses",
        "",
    ]
    if semantic.misses:
        lines.extend([f"- {query_id}" for query_id in semantic.misses])
    else:
        lines.append("- none: every query found at least one expected document in the top five.")

    lexical_lines = [
        "",
        "## Keyword baseline detail",
        "",
        "| # | Query | Expected | First relevant | Recall@5 | RR@5 |",
        "|---|---|---|---|---|---|",
    ]
    for outcome in lexical.outcomes:
        first = outcome.first_relevant_rank
        lexical_lines.append(
            f"| {outcome.query_id} | {outcome.query} | {', '.join(outcome.relevant)} | "
            f"{'miss' if first is None else first} | {outcome.recall:.2f} | "
            f"{outcome.reciprocal_rank:.2f} |"
        )

    (reports_dir / "evaluation.md").write_text(
        "\n".join(lines + lexical_lines) + "\n", encoding="utf-8"
    )

    print(f"model                 : {service.model_name}")
    print(f"documents             : {service.index_size}")
    print(f"document encoding     : {service.index_build_seconds:.2f}s"
          f"{' (cache)' if service.index_loaded_from_cache else ' (built now)'}")
    print(f"query latency (median): {timings['total_query_ms_median']} ms")
    print(f"semantic Recall@5     : {semantic.recall_at_k:.4f}")
    print(f"semantic MRR@5        : {semantic.mrr_at_k:.4f}")
    print(f"keyword  Recall@5     : {lexical.recall_at_k:.4f}")
    print(f"keyword  MRR@5        : {lexical.mrr_at_k:.4f}")
    print(f"semantic misses       : {semantic.misses or 'none'}")
    print(f"report                : {reports_dir / 'evaluation.md'}")


if __name__ == "__main__":
    main()
