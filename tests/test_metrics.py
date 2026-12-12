"""Recall, reciprocal rank and the labelled query file."""

from __future__ import annotations

import pytest

from src.index import load_documents
from src.metrics import (
    EvalQuery,
    evaluate_run,
    load_queries,
    recall_at_k,
    reciprocal_rank_at_k,
)


def test_recall_counts_relevant_documents_inside_top_k():
    ranked = ["d5", "d1", "d9", "d2", "d7", "d3"]
    relevant = ["d1", "d2"]

    assert recall_at_k(ranked, relevant, 5) == 1.0
    assert recall_at_k(ranked, relevant, 2) == 0.5
    assert recall_at_k(ranked, relevant, 1) == 0.0


def test_recall_with_no_relevant_document_retrieved_is_zero():
    assert recall_at_k(["a", "b"], ["c"], 5) == 0.0


def test_reciprocal_rank_rewards_the_first_relevant_position():
    assert reciprocal_rank_at_k(["a", "b", "c"], ["c"], 5) == pytest.approx(1 / 3)
    assert reciprocal_rank_at_k(["a", "b"], ["z"], 2) == 0.0
    assert reciprocal_rank_at_k(["a", "b"], ["a"], 1) == 1.0


def test_evaluate_run_averages_the_two_metrics():
    queries = [
        EvalQuery("q1", "first", ("a",)),
        EvalQuery("q2", "second", ("b",)),
    ]
    rankings = {"first": ["a", "x"], "second": ["y", "x"]}

    report = evaluate_run("dummy", queries, lambda query, k: rankings[query], k=2)

    assert report.recall_at_k == pytest.approx(0.5)
    assert report.mrr_at_k == pytest.approx(0.5)
    assert report.misses == ["q2"]
    assert report.outcomes[0].first_relevant_rank == 1
    assert report.outcomes[1].first_relevant_rank is None


def test_evaluate_run_truncates_ranked_lists_to_k():
    queries = [EvalQuery("q1", "first", ("z",))]

    report = evaluate_run("dummy", queries, lambda query, k: ["a", "b", "z"], k=2)

    assert report.outcomes[0].ranked == ["a", "b"]
    assert report.recall_at_k == 0.0


def test_labelled_queries_reference_existing_documents():
    document_ids = {document.id for document in load_documents()}
    queries = load_queries()

    assert len(queries) >= 20
    for item in queries:
        assert item.query, f"{item.id} has an empty query"
        missing = [doc_id for doc_id in item.relevant if doc_id not in document_ids]
        assert not missing, f"{item.id} points to unknown documents: {missing}"
