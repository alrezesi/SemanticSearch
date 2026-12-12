"""Corpus loading and the persisted embedding index.

Documents are embedded once, written to .cache/index/<model>/ and reused by
every later query. Nothing in the query path re-encodes the corpus.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .embeddings import PROJECT_ROOT, TextEmbedder

DOCUMENTS_PATH = PROJECT_ROOT / "data" / "documents.jsonl"
CACHE_DIR = PROJECT_ROOT / ".cache"


class CorpusError(RuntimeError):
    """Raised when the corpus file is missing, empty or malformed."""


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str
    category: str = ""


def searchable_text(document: Document) -> str:
    """The exact string that gets embedded for a document."""
    return f"{document.title}. {document.text}"


def load_documents(path: Path | str = DOCUMENTS_PATH) -> list[Document]:
    """Read the JSONL corpus, one document per line."""
    corpus_path = Path(path)
    if not corpus_path.exists():
        raise CorpusError(f"corpus file not found: {corpus_path}")

    documents: list[Document] = []
    seen: set[str] = set()
    with corpus_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise CorpusError(f"{corpus_path}:{line_number} is not valid JSON: {exc}") from exc

            doc_id = str(record.get("id", "")).strip()
            text = str(record.get("text", "")).strip()
            if not doc_id or not text:
                raise CorpusError(f"{corpus_path}:{line_number} needs a non-empty id and text")
            if doc_id in seen:
                raise CorpusError(f"{corpus_path}:{line_number} repeats document id {doc_id}")
            seen.add(doc_id)
            documents.append(
                Document(
                    id=doc_id,
                    title=str(record.get("title", "")).strip(),
                    text=text,
                    category=str(record.get("category", "")).strip(),
                )
            )

    if not documents:
        raise CorpusError(f"corpus file contains no documents: {corpus_path}")
    return documents


def corpus_fingerprint(documents: list[Document]) -> str:
    """Stable hash of the corpus content, used to reject stale caches."""
    digest = hashlib.sha1()
    for document in documents:
        digest.update(document.id.encode("utf-8"))
        digest.update(b"\x1f")
        digest.update(searchable_text(document).encode("utf-8"))
        digest.update(b"\x1e")
    return digest.hexdigest()


def index_directory(cache_dir: Path | str, model_name: str) -> Path:
    """One cache directory per model, derived from its name."""
    slug = re.sub(r"[^A-Za-z0-9]+", "-", model_name).strip("-").lower()
    return Path(cache_dir) / "index" / slug


@dataclass
class EmbeddingIndex:
    """Document vectors held in memory, one row per document."""

    documents: list[Document]
    vectors: np.ndarray
    model_name: str
    fingerprint: str
    build_seconds: float = 0.0
    loaded_from_cache: bool = False

    def __post_init__(self) -> None:
        self.vectors = np.asarray(self.vectors, dtype=np.float32)
        if self.vectors.ndim != 2:
            raise ValueError("vectors must be a 2-D array")
        if self.vectors.shape[0] != len(self.documents):
            raise ValueError(
                f"got {self.vectors.shape[0]} vectors for {len(self.documents)} documents"
            )

    @property
    def dimension(self) -> int:
        return int(self.vectors.shape[1]) if self.vectors.size else 0

    @property
    def size(self) -> int:
        return len(self.documents)

    @classmethod
    def build(cls, documents: list[Document], embedder: TextEmbedder) -> "EmbeddingIndex":
        """Embed every document once and return the index."""
        started = time.perf_counter()
        vectors = embedder.embed_documents([searchable_text(document) for document in documents])
        elapsed = time.perf_counter() - started
        return cls(
            documents=list(documents),
            vectors=vectors,
            model_name=embedder.model_name,
            fingerprint=corpus_fingerprint(documents),
            build_seconds=elapsed,
        )

    def search(self, query_vector: np.ndarray, top_k: int) -> list[tuple[Document, float]]:
        """Cosine similarity against every document, best first."""
        if not self.size:
            return []
        query = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        if query.shape[0] != self.dimension:
            raise ValueError(
                f"query has {query.shape[0]} dimensions but the index has {self.dimension}"
            )
        scores = self.vectors @ query
        limit = min(top_k, self.size)
        # Stable sort keeps equal scores in corpus order, so runs are reproducible.
        order = np.argsort(-scores, kind="stable")[:limit]
        return [(self.documents[int(i)], float(scores[int(i)])) for i in order]

    def save(self, directory: Path | str) -> Path:
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        np.save(target / "vectors.npy", self.vectors)
        meta = {
            "model_name": self.model_name,
            "fingerprint": self.fingerprint,
            "count": self.size,
            "dimension": self.dimension,
            "build_seconds": round(self.build_seconds, 4),
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        (target / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(
        cls,
        directory: Path | str,
        documents: list[Document],
        model_name: str,
    ) -> "EmbeddingIndex | None":
        """Load the cache when it matches this corpus and model, else None."""
        target = Path(directory)
        vectors_path = target / "vectors.npy"
        meta_path = target / "meta.json"
        if not vectors_path.exists() or not meta_path.exists():
            return None

        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            vectors = np.load(vectors_path)
        except (OSError, json.JSONDecodeError, ValueError):
            return None

        if meta.get("model_name") != model_name:
            return None
        if meta.get("fingerprint") != corpus_fingerprint(documents):
            return None
        if vectors.ndim != 2 or vectors.shape[0] != len(documents):
            return None

        return cls(
            documents=list(documents),
            vectors=vectors,
            model_name=model_name,
            fingerprint=str(meta.get("fingerprint", "")),
            build_seconds=float(meta.get("build_seconds", 0.0)),
            loaded_from_cache=True,
        )
