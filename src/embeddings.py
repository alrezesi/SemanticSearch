"""Text to vector encoding with a Sentence Transformers model.

This module is the only place where a model is loaded. Documents and queries
go through the same encoder and every vector is L2 normalised, so a dot
product is the cosine similarity.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Small, fast and English only: a reasonable default for this corpus.
# experiments/compare_models.py evaluates the alternatives.
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_BATCH_SIZE = 32

# Optional hand-downloaded snapshots, used instead of the hub when present.
LOCAL_MODELS_DIR = PROJECT_ROOT / ".cache" / "models"


def resolve_model(model_name: str) -> str:
    """Load from a local snapshot when one exists, otherwise use the hub name."""
    candidate = LOCAL_MODELS_DIR / model_name.replace("/", "__")
    if (candidate / "config.json").is_file():
        return str(candidate)
    return model_name


class TextEmbedder(Protocol):
    """Anything that can turn text into normalised vectors."""

    model_name: str
    dimension: int

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def normalize_rows(vectors: np.ndarray) -> np.ndarray:
    """Scale every row to unit length so that dot product == cosine similarity."""
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return (matrix / norms).astype(np.float32)


class SentenceTransformerEmbedder:
    """Thin wrapper around sentence_transformers.SentenceTransformer."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: str | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
        model: object | None = None,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.load_seconds = 0.0
        self.model_source = resolve_model(model_name)

        if model is None:
            # Imported lazily: importing torch costs seconds and unit tests that
            # use a fake embedder should not pay for it.
            from sentence_transformers import SentenceTransformer

            started = time.perf_counter()
            model = SentenceTransformer(self.model_source, device=device)
            self.load_seconds = time.perf_counter() - started
        self._model = model

    @property
    def dimension(self) -> int:
        # sentence-transformers 5 renamed the getter; older releases only have
        # get_sentence_embedding_dimension.
        getter = getattr(self._model, "get_embedding_dimension", None) or (
            self._model.get_sentence_embedding_dimension
        )
        return int(getter())

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        items = [str(text) for text in texts]
        if not items:
            return np.zeros((0, self.dimension), dtype=np.float32)
        vectors = self._model.encode(
            items,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


def model_from_env() -> str:
    """Model name from SEMANTIC_SEARCH_MODEL, falling back to the default."""
    return os.getenv("SEMANTIC_SEARCH_MODEL") or DEFAULT_MODEL
