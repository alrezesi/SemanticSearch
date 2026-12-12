"""A paraphrased question that shares no words with its answer.

The lexical baseline scores the correct document 0.0 because none of its
query words appear in it; the embedding model still ranks it first.
"""

from __future__ import annotations

import pytest

from src.index import Document
from src.search import LexicalIndex, SemanticSearch

QUERY = "I cannot remember my secret code for signing in"

DOCUMENTS = [
    Document(
        "gold",
        "Recover a forgotten passphrase",
        "Instructions for recovering a forgotten passphrase appear on the sign-in screen.",
    ),
    Document("shipping", "Shipping windows", "Warehouse parcels leave within two business days."),
    Document("returns", "Returns policy", "Send items back within fourteen days for a refund."),
    Document("tax", "VAT invoices", "Business customers can download a tax invoice each month."),
    Document("themes", "Theme colours", "Change the palette and typography in the theme editor."),
    Document(
        "stock",
        "Stock alerts",
        "Warnings are emailed when a variant falls below its reorder level.",
    ),
]


def test_lexical_baseline_gives_the_correct_document_no_credit():
    index = LexicalIndex(DOCUMENTS)

    scores = dict((document.id, score) for document, score in index.scores(QUERY))
    ranking = [document.id for document, _ in index.search(QUERY, 5)]

    assert scores["gold"] == 0.0
    assert ranking == []


def test_semantic_search_finds_the_paraphrased_answer(real_embedder, tmp_cache):
    service = SemanticSearch(
        embedder=real_embedder, documents=DOCUMENTS, cache_dir=tmp_cache
    )

    result = service.search(QUERY, top_k=5)

    assert result.hits[0].document.id == "gold"
    assert result.hits[0].score > 0.3
