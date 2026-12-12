"""Query time search: semantic retrieval plus a keyword baseline.

SemanticSearch embeds the corpus once (through the cache in index.py) and
answers each query by embedding only the query and comparing vectors.
LexicalIndex is the word-matching baseline used in the evaluation.
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

from .embeddings import SentenceTransformerEmbedder, TextEmbedder, model_from_env
from .index import (
    CACHE_DIR,
    DOCUMENTS_PATH,
    Document,
    EmbeddingIndex,
    index_directory,
    load_documents,
    searchable_text,
)

DEFAULT_TOP_K = 5
MAX_TOP_K = 50


class SearchError(RuntimeError):
    """Base class for errors the API turns into HTTP responses."""


class InvalidQueryError(SearchError):
    """The query is empty or not a string."""


class InvalidTopKError(SearchError):
    """top_k is not an integer inside the allowed range."""


class EmptyIndexError(SearchError):
    """No document is indexed, so nothing can be ranked."""


class ModelError(SearchError):
    """The embedding model failed while encoding."""


@dataclass(frozen=True)
class SearchHit:
    document: Document
    score: float


@dataclass
class SearchResult:
    query: str
    hits: list[SearchHit]
    model_name: str
    embed_ms: float
    search_ms: float
    index_size: int

    @property
    def latency_ms(self) -> float:
        return self.embed_ms + self.search_ms

    @property
    def ids(self) -> list[str]:
        return [hit.document.id for hit in self.hits]


class SemanticSearch:
    """Semantic search over a JSONL corpus with a reusable on-disk index."""

    def __init__(
        self,
        model_name: str | None = None,
        documents_path: Path | str | None = None,
        cache_dir: Path | str | None = None,
        embedder: TextEmbedder | None = None,
        documents: Sequence[Document] | None = None,
    ) -> None:
        if embedder is not None:
            self._embedder = embedder
            self.model_name = embedder.model_name
        else:
            self.model_name = model_name or model_from_env()
            self._embedder = SentenceTransformerEmbedder(self.model_name)

        self.documents_path = Path(documents_path or DOCUMENTS_PATH)
        self.cache_dir = Path(cache_dir or CACHE_DIR)
        self.documents: list[Document] = (
            list(documents) if documents is not None else load_documents(self.documents_path)
        )

        self._index: EmbeddingIndex | None = None
        self.index_build_seconds = 0.0
        self.index_loaded_from_cache = False
        if self.documents:
            self._prepare_index()

    # ------------------------------------------------------------------ setup

    @property
    def embedder(self) -> TextEmbedder:
        return self._embedder

    @property
    def index_size(self) -> int:
        return self._index.size if self._index else 0

    @property
    def index_dimension(self) -> int:
        return self._index.dimension if self._index else int(self._embedder.dimension)

    def _prepare_index(self) -> None:
        directory = index_directory(self.cache_dir, self.model_name)
        cached = EmbeddingIndex.load(directory, self.documents, self.model_name)
        if cached is not None and cached.dimension != int(self._embedder.dimension):
            cached = None  # cache from a different vector size, rebuild it
        if cached is not None:
            self._index = cached
            self.index_loaded_from_cache = True
            self.index_build_seconds = cached.build_seconds
            return

        index = EmbeddingIndex.build(self.documents, self._embedder)
        try:
            index.save(directory)
        except OSError:
            # A read-only cache must not stop the service; the index stays in memory.
            pass
        self._index = index
        self.index_build_seconds = index.build_seconds

    # ----------------------------------------------------------------- search

    def search(self, query: str, top_k: int = DEFAULT_TOP_K) -> SearchResult:
        """Return the best matching documents for one query."""
        text = query.strip() if isinstance(query, str) else ""
        if not text:
            raise InvalidQueryError("query must be a non-empty string")

        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise InvalidTopKError(f"top_k must be an integer, got {top_k!r}")
        if not 1 <= top_k <= MAX_TOP_K:
            raise InvalidTopKError(f"top_k must be between 1 and {MAX_TOP_K}, got {top_k}")

        if self._index is None or self._index.size == 0:
            raise EmptyIndexError("no documents are indexed")

        started = time.perf_counter()
        try:
            vector = self._embedder.embed_query(text)
        except Exception as exc:  # model, device or dependency failure
            raise ModelError(f"the embedding model failed: {exc}") from exc
        embed_ms = (time.perf_counter() - started) * 1000.0

        started = time.perf_counter()
        pairs = self._index.search(vector, top_k)
        search_ms = (time.perf_counter() - started) * 1000.0

        return SearchResult(
            query=text,
            hits=[SearchHit(document=document, score=score) for document, score in pairs],
            model_name=self.model_name,
            embed_ms=embed_ms,
            search_ms=search_ms,
            index_size=self._index.size,
        )


# --------------------------------------------------------------------- lexical

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    """a about after all also am an and any are as at be been before but by can could did do
    does for from had has have he her here how i if in into is it its just me more most my no
    not of on only or other our out over she should so some such than that the their them then
    there these they this to too up very was we were what when where which who why will with
    would you your""".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens without stopwords. Deliberately simple."""
    return [
        token
        for token in TOKEN_PATTERN.findall(text.lower())
        if token not in STOPWORDS and len(token) > 1
    ]


class LexicalIndex:
    """IDF-weighted token overlap: the classic keyword baseline.

    A document scores 1.0 when it contains every meaningful query word, 0.0
    when it shares none. No stemming and no synonyms, which is exactly why
    paraphrased questions miss.
    """

    def __init__(self, documents: Iterable[Document]) -> None:
        self.documents = list(documents)
        self._tokens = [set(tokenize(searchable_text(doc))) for doc in self.documents]
        document_frequency: Counter[str] = Counter()
        for tokens in self._tokens:
            document_frequency.update(tokens)
        total = max(len(self.documents), 1)
        self._idf = {
            token: math.log((total + 1) / (count + 1)) + 1.0
            for token, count in document_frequency.items()
        }

    def scores(self, query: str) -> list[tuple[Document, float]]:
        query_tokens = set(tokenize(query))
        total_weight = sum(self._idf.get(token, 1.0) for token in query_tokens) or 1.0
        results: list[tuple[Document, float]] = []
        for document, tokens in zip(self.documents, self._tokens):
            weight = sum(self._idf.get(token, 1.0) for token in query_tokens & tokens)
            results.append((document, weight / total_weight))
        results.sort(key=lambda pair: (-pair[1], pair[0].id))
        return results

    def search(self, query: str, top_k: int = DEFAULT_TOP_K) -> list[tuple[Document, float]]:
        """Only documents that share at least one query word are returned."""
        matched = [pair for pair in self.scores(query) if pair[1] > 0.0]
        return matched[:top_k]


def lexical_ranker(documents: Iterable[Document]) -> Callable[[str, int], list[str]]:
    """Adapt LexicalIndex to the (query, k) -> document ids signature metrics uses."""
    index = LexicalIndex(documents)

    def rank(query: str, k: int) -> list[str]:
        return [document.id for document, _ in index.search(query, k)]

    return rank
