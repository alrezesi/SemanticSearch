"""Shared test fixtures.

A deterministic bag-of-words embedder keeps the search, API and metrics tests
fast and offline. Tests that need the real model use the session-scoped
`real_embedder` fixture and are skipped when the model cannot be loaded.
"""

from __future__ import annotations

import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.embeddings import SentenceTransformerEmbedder, normalize_rows  # noqa: E402
from src.index import Document  # noqa: E402


class FakeEmbedder:
    """Hashed bag-of-words vectors: deterministic, no model download."""

    model_name = "fake/bow-embedder"

    def __init__(self, dimension: int = 64) -> None:
        self.dimension = dimension
        self.encode_calls = 0

    def _vector(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dimension, dtype=np.float32)
        for token in text.lower().split():
            vector[zlib.crc32(token.encode("utf-8")) % self.dimension] += 1.0
        return normalize_rows(vector)[0]

    def embed_documents(self, texts) -> np.ndarray:
        items = list(texts)
        self.encode_calls += 1
        if not items:
            return np.zeros((0, self.dimension), dtype=np.float32)
        return np.stack([self._vector(text) for text in items])

    def embed_query(self, text: str) -> np.ndarray:
        return self._vector(text)


@pytest.fixture()
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture()
def sample_documents() -> list[Document]:
    return [
        Document("d1", "Reset a password", "Open security settings to choose a new password."),
        Document("d2", "Shipping rates", "Delivery cost depends on weight and destination."),
        Document("d3", "Return a parcel", "Send the item back within fourteen days for a refund."),
        Document("d4", "Payment failures", "A declined card blocks the order until the shopper retries."),
        Document("d5", "Custom domain", "Point the domain records to the store address."),
        Document("d6", "Discount codes", "Create a coupon with a usage limit for a promotion."),
    ]


@pytest.fixture()
def tmp_cache(tmp_path: Path) -> Path:
    return tmp_path / "cache"


@pytest.fixture(scope="session")
def real_embedder() -> SentenceTransformerEmbedder:
    """The real model, skipped when it cannot be downloaded or loaded."""
    try:
        return SentenceTransformerEmbedder()
    except Exception as exc:  # pragma: no cover - depends on the machine
        pytest.skip(f"sentence-transformers model unavailable: {exc}")
