"""Search behaviour: ranking, limits, validation, caching and the lexical baseline."""

from __future__ import annotations

import pytest

from src.search import (
    MAX_TOP_K,
    EmptyIndexError,
    InvalidQueryError,
    InvalidTopKError,
    LexicalIndex,
    SemanticSearch,
)


def make_service(sample_documents, fake_embedder, cache_dir) -> SemanticSearch:
    return SemanticSearch(
        embedder=fake_embedder, documents=sample_documents, cache_dir=cache_dir
    )


def test_search_returns_results_sorted_by_similarity(
    sample_documents, fake_embedder, tmp_cache
):
    service = make_service(sample_documents, fake_embedder, tmp_cache)

    result = service.search("password", top_k=4)

    scores = [hit.score for hit in result.hits]
    assert len(result.hits) == 4
    assert scores == sorted(scores, reverse=True)
    assert result.hits[0].document.id == "d1"
    assert result.model_name == fake_embedder.model_name
    assert result.embed_ms >= 0.0 and result.search_ms >= 0.0


def test_search_limits_results_to_available_documents(
    sample_documents, fake_embedder, tmp_cache
):
    service = make_service(sample_documents, fake_embedder, tmp_cache)

    result = service.search("password", top_k=MAX_TOP_K)

    assert len(result.hits) == len(sample_documents)


@pytest.mark.parametrize("query", ["", "   ", "\n\t", None])
def test_search_rejects_blank_query(sample_documents, fake_embedder, tmp_cache, query):
    service = make_service(sample_documents, fake_embedder, tmp_cache)

    with pytest.raises(InvalidQueryError):
        service.search(query)


@pytest.mark.parametrize("top_k", [0, -3, MAX_TOP_K + 1, 2.5, "3", True])
def test_search_rejects_invalid_top_k(sample_documents, fake_embedder, tmp_cache, top_k):
    service = make_service(sample_documents, fake_embedder, tmp_cache)

    with pytest.raises(InvalidTopKError):
        service.search("password", top_k=top_k)


def test_search_on_empty_corpus_raises(fake_embedder, tmp_cache):
    service = SemanticSearch(embedder=fake_embedder, documents=[], cache_dir=tmp_cache)

    assert service.index_size == 0
    with pytest.raises(EmptyIndexError):
        service.search("password")


def test_document_vectors_are_cached_between_instances(sample_documents, tmp_cache):
    from conftest import FakeEmbedder

    first_embedder = FakeEmbedder()
    first = SemanticSearch(
        embedder=first_embedder, documents=sample_documents, cache_dir=tmp_cache
    )
    assert first_embedder.encode_calls == 1
    assert first.index_loaded_from_cache is False

    second_embedder = FakeEmbedder()
    second = SemanticSearch(
        embedder=second_embedder, documents=sample_documents, cache_dir=tmp_cache
    )
    assert second_embedder.encode_calls == 0
    assert second.index_loaded_from_cache is True

    assert first.search("password", 3).ids == second.search("password", 3).ids


def test_lexical_baseline_matches_words_not_meaning(sample_documents):
    index = LexicalIndex(sample_documents)

    ranked = [document.id for document, _ in index.search("refund", 3)]

    assert ranked[0] == "d3"
    assert index.search("parcel", 1)[0][1] > 0.0


def test_lexical_baseline_returns_nothing_for_an_unrelated_query(sample_documents):
    index = LexicalIndex(sample_documents)

    scores = dict((document.id, score) for document, score in index.scores("xylophone"))

    assert scores["d1"] == 0.0
    assert max(scores.values()) == 0.0
    assert index.search("xylophone", 3) == []
