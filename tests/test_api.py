"""API contract: health, happy path, invalid input, empty index and model errors."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.api import create_app
from src.search import SemanticSearch


def build_client(sample_documents, fake_embedder, cache_dir) -> tuple[TestClient, SemanticSearch]:
    service = SemanticSearch(
        embedder=fake_embedder, documents=sample_documents, cache_dir=cache_dir
    )
    return TestClient(create_app(service)), service


@pytest.fixture()
def client(sample_documents, fake_embedder, tmp_cache):
    test_client, _ = build_client(sample_documents, fake_embedder, tmp_cache)
    with test_client as running:
        yield running


def test_health_reports_a_ready_index(client):
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["documents"] == 6
    assert body["model"] == "fake/bow-embedder"
    assert body["dimension"] == 64


def test_search_returns_documents_ids_and_scores(client):
    response = client.post("/search", json={"query": "password", "top_k": 3})

    assert response.status_code == 200
    body = response.json()
    assert body["query"] == "password"
    assert body["top_k"] == 3
    assert body["model"] == "fake/bow-embedder"
    assert len(body["results"]) == 3
    assert body["took_ms"] >= 0.0

    scores = [hit["score"] for hit in body["results"]]
    assert scores == sorted(scores, reverse=True)
    for hit in body["results"]:
        assert set(hit) == {"doc_id", "title", "text", "score"}
    assert body["results"][0]["doc_id"] == "d1"


def test_search_defaults_to_five_results(client):
    body = client.post("/search", json={"query": "parcel"}).json()

    assert body["top_k"] == 5
    assert len(body["results"]) == 5


@pytest.mark.parametrize("payload", [{}, {"query": ""}, {"query": "   "}, {"query": 7}])
def test_search_rejects_missing_or_blank_query(client, payload):
    assert client.post("/search", json=payload).status_code == 422


@pytest.mark.parametrize("top_k", [0, -1, 51, 2.5, "three"])
def test_search_rejects_invalid_top_k(client, top_k):
    response = client.post("/search", json={"query": "password", "top_k": top_k})

    assert response.status_code == 422


def test_search_on_empty_corpus_returns_503(fake_embedder, tmp_cache):
    service = SemanticSearch(embedder=fake_embedder, documents=[], cache_dir=tmp_cache)
    with TestClient(create_app(service)) as client:
        search_response = client.post("/search", json={"query": "password"})
        health_response = client.get("/health")

    assert search_response.status_code == 503
    assert "indexed" in search_response.json()["detail"]
    assert health_response.status_code == 200
    assert health_response.json()["status"] == "degraded"
    assert health_response.json()["documents"] == 0


def test_model_failure_returns_500(sample_documents, fake_embedder, tmp_cache, monkeypatch):
    client, service = build_client(sample_documents, fake_embedder, tmp_cache)

    def explode(_query: str):
        raise RuntimeError("model crashed")

    monkeypatch.setattr(service.embedder, "embed_query", explode)

    with client:
        response = client.post("/search", json={"query": "password"})

    assert response.status_code == 500
    assert "model crashed" in response.json()["detail"]


def test_startup_failure_keeps_the_service_up(tmp_cache, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("cannot load model")

    monkeypatch.setattr("src.api.SemanticSearch", broken)

    with TestClient(create_app()) as client:
        health = client.get("/health")
        search = client.post("/search", json={"query": "password"})

    assert health.status_code == 200
    assert health.json()["status"] == "degraded"
    assert search.status_code == 503
