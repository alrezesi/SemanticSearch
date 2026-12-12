"""Retrieval metrics and the labelled evaluation set.

Metrics are computed from document ids only: a ranked list is compared with
the expected relevant ids, never with the similarity scores themselves.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from statistics import mean
from pathlib import Path
from typing import Callable, Sequence

from .embeddings import PROJECT_ROOT

QUERIES_PATH = PROJECT_ROOT / "data" / "queries.jsonl"


class QueryFileError(RuntimeError):
    """Raised when the labelled query file is missing or malformed."""


@dataclass(frozen=True)
class EvalQuery:
    id: str
    query: str
    relevant: tuple[str, ...]


def load_queries(path: Path | str = QUERIES_PATH) -> list[EvalQuery]:
    """Read the labelled queries, one JSON object per line."""
    query_path = Path(path)
    if not query_path.exists():
        raise QueryFileError(f"query file not found: {query_path}")

    queries: list[EvalQuery] = []
    with query_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise QueryFileError(f"{query_path}:{line_number} is not valid JSON: {exc}") from exc
            relevant = tuple(str(item) for item in record.get("relevant", []) if str(item))
            if not relevant:
                raise QueryFileError(f"{query_path}:{line_number} has no relevant document ids")
            queries.append(
                EvalQuery(
                    id=str(record.get("id", f"line-{line_number}")),
                    query=str(record.get("query", "")).strip(),
                    relevant=relevant,
                )
            )

    if not queries:
        raise QueryFileError(f"query file contains no queries: {query_path}")
    return queries


def recall_at_k(ranked_ids: Sequence[str], relevant_ids: Sequence[str], k: int = 5) -> float:
    """Share of the relevant documents that appear in the first k results."""
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    retrieved = set(list(ranked_ids)[: max(k, 0)])
    return len(relevant & retrieved) / len(relevant)


def reciprocal_rank_at_k(
    ranked_ids: Sequence[str], relevant_ids: Sequence[str], k: int = 5
) -> float:
    """1 / rank of the first relevant document inside the first k results."""
    relevant = set(relevant_ids)
    for position, doc_id in enumerate(list(ranked_ids)[: max(k, 0)], start=1):
        if doc_id in relevant:
            return 1.0 / position
    return 0.0


@dataclass
class QueryOutcome:
    query_id: str
    query: str
    relevant: list[str]
    ranked: list[str]
    recall: float
    reciprocal_rank: float

    @property
    def first_relevant_rank(self) -> int | None:
        for position, doc_id in enumerate(self.ranked, start=1):
            if doc_id in self.relevant:
                return position
        return None

    @property
    def hit(self) -> bool:
        return self.recall > 0.0


@dataclass
class RunReport:
    label: str
    k: int
    outcomes: list[QueryOutcome]

    @property
    def recall_at_k(self) -> float:
        return mean([outcome.recall for outcome in self.outcomes]) if self.outcomes else 0.0

    @property
    def mrr_at_k(self) -> float:
        return (
            mean([outcome.reciprocal_rank for outcome in self.outcomes])
            if self.outcomes
            else 0.0
        )

    @property
    def misses(self) -> list[str]:
        return [outcome.query_id for outcome in self.outcomes if not outcome.hit]

    def to_dict(self) -> dict[str, object]:
        return {
            "label": self.label,
            "k": self.k,
            "recall_at_k": round(self.recall_at_k, 4),
            "mrr_at_k": round(self.mrr_at_k, 4),
            "queries": len(self.outcomes),
            "misses": self.misses,
            "outcomes": [
                {
                    "query_id": outcome.query_id,
                    "query": outcome.query,
                    "relevant": outcome.relevant,
                    "ranked": outcome.ranked,
                    "first_relevant_rank": outcome.first_relevant_rank,
                    "recall": round(outcome.recall, 4),
                    "reciprocal_rank": round(outcome.reciprocal_rank, 4),
                }
                for outcome in self.outcomes
            ],
        }


def evaluate_run(
    label: str,
    queries: Sequence[EvalQuery],
    rank: Callable[[str, int], list[str]],
    k: int = 5,
) -> RunReport:
    """Rank every query with `rank` and score the ranked id lists."""
    outcomes = []
    for item in queries:
        ranked = list(rank(item.query, k))
        outcomes.append(
            QueryOutcome(
                query_id=item.id,
                query=item.query,
                relevant=list(item.relevant),
                ranked=ranked[:k],
                recall=recall_at_k(ranked, item.relevant, k),
                reciprocal_rank=reciprocal_rank_at_k(ranked, item.relevant, k),
            )
        )
    return RunReport(label=label, k=k, outcomes=outcomes)
