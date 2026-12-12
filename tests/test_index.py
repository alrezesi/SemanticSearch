"""Corpus loading, index building and cache round-trip tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.index import (
    CorpusError,
    Document,
    EmbeddingIndex,
    corpus_fingerprint,
    index_directory,
    load_documents,
)


def test_build_index_has_one_normalised_vector_per_document(
    sample_documents, fake_embedder
):
    index = EmbeddingIndex.build(sample_documents, fake_embedder)

    assert index.size == len(sample_documents)
    assert index.dimension == fake_embedder.dimension
    assert index.build_seconds >= 0.0
    np.testing.assert_allclose(np.linalg.norm(index.vectors, axis=1), 1.0, atol=1e-5)


def test_index_rejects_mismatched_vector_count(sample_documents, fake_embedder):
    vectors = fake_embedder.embed_documents(["one", "two"])

    with pytest.raises(ValueError):
        EmbeddingIndex(
            documents=sample_documents,
            vectors=vectors,
            model_name=fake_embedder.model_name,
            fingerprint=corpus_fingerprint(sample_documents),
        )


def test_save_and_load_round_trip(sample_documents, fake_embedder, tmp_cache):
    index = EmbeddingIndex.build(sample_documents, fake_embedder)
    directory = index_directory(tmp_cache, fake_embedder.model_name)
    index.save(directory)

    loaded = EmbeddingIndex.load(directory, sample_documents, fake_embedder.model_name)

    assert loaded is not None
    assert loaded.loaded_from_cache is True
    assert [document.id for document in loaded.documents] == [
        document.id for document in sample_documents
    ]
    np.testing.assert_allclose(loaded.vectors, index.vectors)


def test_load_returns_none_when_the_corpus_changes(sample_documents, fake_embedder, tmp_cache):
    index = EmbeddingIndex.build(sample_documents, fake_embedder)
    directory = index_directory(tmp_cache, fake_embedder.model_name)
    index.save(directory)

    changed = [Document("d1", "Different title", "Different text.")]
    assert EmbeddingIndex.load(directory, changed, fake_embedder.model_name) is None


def test_load_returns_none_for_another_model(sample_documents, fake_embedder, tmp_cache):
    index = EmbeddingIndex.build(sample_documents, fake_embedder)
    directory = index_directory(tmp_cache, fake_embedder.model_name)
    index.save(directory)

    assert EmbeddingIndex.load(directory, sample_documents, "some/other-model") is None


def test_load_returns_none_without_cache_files(sample_documents, tmp_cache):
    assert EmbeddingIndex.load(tmp_cache / "index" / "missing", sample_documents, "m") is None


def test_corpus_fingerprint_changes_with_content(sample_documents):
    changed = list(sample_documents)
    changed[0] = Document(changed[0].id, changed[0].title, changed[0].text + " Extra.")

    assert corpus_fingerprint(sample_documents) == corpus_fingerprint(list(sample_documents))
    assert corpus_fingerprint(sample_documents) != corpus_fingerprint(changed)


def test_bundled_corpus_has_at_least_one_hundred_unique_documents():
    documents = load_documents()

    assert len(documents) >= 100
    assert len({document.id for document in documents}) == len(documents)
    assert all(document.text for document in documents)


@pytest.mark.parametrize(
    "content",
    [
        "{not json}\n",
        "\n\n",
        '{"id": "doc_1", "title": "t", "text": "some text"}\n' * 2,
    ],
)
def test_load_documents_rejects_bad_corpora(tmp_path: Path, content: str):
    path = tmp_path / "corpus.jsonl"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(CorpusError):
        load_documents(path)
