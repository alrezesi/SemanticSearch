"""Compare several embedding models on the same documents and queries.

Writes reports/model_comparison.md and reports/model_comparison.json.

    python experiments/compare_models.py
    python experiments/compare_models.py --models sentence-transformers/all-MiniLM-L6-v2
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

from src.index import load_documents  # noqa: E402
from src.metrics import evaluate_run, load_queries  # noqa: E402
from src.search import DEFAULT_TOP_K, SemanticSearch, lexical_ranker  # noqa: E402

REPORTS_DIR = PROJECT_ROOT / "reports"

DEFAULT_MODELS = [
    # 22M parameters, 384 dimensions: the speed baseline.
    "sentence-transformers/all-MiniLM-L6-v2",
    # 109M parameters, 768 dimensions: the general quality baseline.
    "sentence-transformers/all-mpnet-base-v2",
    # 109M parameters, 768 dimensions, trained on question/answer pairs.
    "sentence-transformers/multi-qa-mpnet-base-dot-v1",
]


def median(values: list[float]) -> float:
    ordered = sorted(values)
    return round(ordered[len(ordered) // 2], 3) if ordered else 0.0


def measure(model_name: str, queries, top_k: int) -> dict:
    """Build the index for one model and score every labelled query."""
    started = time.perf_counter()
    service = SemanticSearch(model_name=model_name)
    startup_seconds = time.perf_counter() - started

    results = {}

    def rank(query: str, k: int) -> list[str]:
        result = service.search(query, k)
        results[query] = result
        return result.ids

    report = evaluate_run(model_name, queries, rank, k=top_k)
    return {
        "model": model_name,
        "dimension": service.index_dimension,
        "documents": service.index_size,
        "document_encode_seconds": round(service.index_build_seconds, 3),
        "index_from_cache": service.index_loaded_from_cache,
        "model_load_seconds": round(service.embedder.load_seconds, 3),
        "startup_seconds": round(startup_seconds, 3),
        "query_embed_ms_median": median([r.embed_ms for r in results.values()]),
        "query_total_ms_median": median([r.latency_ms for r in results.values()]),
        "recall_at_k": round(report.recall_at_k, 4),
        "mrr_at_k": round(report.mrr_at_k, 4),
        "hits": len(report.outcomes) - len(report.misses),
        "misses": report.misses,
        "report": report,
        "first_rank": {
            outcome.query_id: outcome.first_relevant_rank for outcome in report.outcomes
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help="models to compare")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    args = parser.parse_args()

    queries = load_queries()
    documents = load_documents()
    runs = [measure(model_name, queries, args.top_k) for model_name in args.models]

    lexical = evaluate_run(
        "lexical-baseline", queries, lexical_ranker(documents), k=args.top_k
    )

    reports_dir = REPORTS_DIR
    reports_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "top_k": args.top_k,
        "documents": runs[0]["documents"],
        "queries": len(queries),
        "models": [
            {key: value for key, value in run.items() if key not in {"report", "first_rank"}}
            for run in runs
        ],
        "lexical": {
            "recall_at_k": round(lexical.recall_at_k, 4),
            "mrr_at_k": round(lexical.mrr_at_k, 4),
            "misses": lexical.misses,
        },
        "per_query_first_rank": {
            outcome.query_id: {
                "query": outcome.query,
                "expected": outcome.relevant,
                **{run["model"].split("/")[-1]: run["first_rank"][outcome.query_id] for run in runs},
            }
            for outcome in runs[0]["report"].outcomes
        },
    }
    (reports_dir / "model_comparison.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = [
        "# Model comparison",
        "",
        f"- Documents: {runs[0]['documents']}",
        f"- Labelled queries: {len(queries)}",
        f"- k: {args.top_k}",
        "- Same documents, queries and gold labels for every row.",
        "",
        "## Aggregate",
        "",
        "| Model | Dim | Doc encode (s) | Query embed (ms, median) | Query total (ms, median) | Recall@5 | MRR@5 | Hits |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for run in runs:
        lines.append(
            f"| `{run['model']}` | {run['dimension']} | {run['document_encode_seconds']} | "
            f"{run['query_embed_ms_median']} | {run['query_total_ms_median']} | "
            f"{run['recall_at_k']:.4f} | {run['mrr_at_k']:.4f} | "
            f"{run['hits']}/{len(queries)} |"
        )
    lines.append(
        f"| keyword baseline | - | - | - | - | {lexical.recall_at_k:.4f} | "
        f"{lexical.mrr_at_k:.4f} | "
        f"{len(lexical.outcomes) - len(lexical.misses)}/{len(queries)} |"
    )

    lines += [
        "",
        "## Rank of the first expected document per query",
        "",
        "Lower is better, `miss` means no expected document in the top "
        f"{args.top_k}.",
        "",
        "| # | Query | "
        + " | ".join(run["model"].split("/")[-1] for run in runs)
        + " |",
        "|---|---|" + "---|" * len(runs),
    ]
    for outcome in runs[0]["report"].outcomes:
        cells = []
        for run in runs:
            rank = run["first_rank"][outcome.query_id]
            cells.append("miss" if rank is None else str(rank))
        lines.append(f"| {outcome.query_id} | {outcome.query} | " + " | ".join(cells) + " |")

    lines += ["", "## Misses per model", ""]
    for run in runs:
        lines.append(f"- `{run['model']}`: {', '.join(run['misses']) if run['misses'] else 'none'}")

    (reports_dir / "model_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    header = f"{'model':<52}{'dim':>5}{'enc s':>8}{'q ms':>8}{'R@5':>8}{'MRR@5':>8}{'hits':>7}"
    print(header)
    print("-" * len(header))
    for run in runs:
        name = run["model"].split("/")[-1]
        print(
            f"{name:<52}{run['dimension']:>5}{run['document_encode_seconds']:>8.2f}"
            f"{run['query_total_ms_median']:>8.2f}{run['recall_at_k']:>8.4f}"
            f"{run['mrr_at_k']:>8.4f}{run['hits']:>4}/{len(queries)}"
        )
    print(
        f"{'keyword baseline':<52}{'-':>5}{'-':>8}{'-':>8}"
        f"{lexical.recall_at_k:>8.4f}{lexical.mrr_at_k:>8.4f}"
        f"{len(lexical.outcomes) - len(lexical.misses):>4}/{len(queries)}"
    )
    print(f"\nreport: {reports_dir / 'model_comparison.md'}")


if __name__ == "__main__":
    main()
