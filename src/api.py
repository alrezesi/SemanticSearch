"""FastAPI service around SemanticSearch.

Run it with:  uvicorn src.api:app --port 8000
Configuration is read from the environment:
    SEMANTIC_SEARCH_MODEL  model name (default: all-MiniLM-L6-v2)
    SEMANTIC_SEARCH_DOCS   corpus path   (default: data/documents.jsonl)
    SEMANTIC_SEARCH_CACHE  index cache   (default: .cache)

Error behaviour:
    422  invalid input (blank query, top_k outside 1..50)
    500  the embedding model raised while encoding
    503  no index at start-up (for example an empty corpus)
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from .embeddings import model_from_env
from .index import CACHE_DIR, DOCUMENTS_PATH
from .search import (
    DEFAULT_TOP_K,
    MAX_TOP_K,
    EmptyIndexError,
    InvalidQueryError,
    InvalidTopKError,
    ModelError,
    SemanticSearch,
)


class SearchRequest(BaseModel):
    query: str = Field(
        ...,
        max_length=2000,
        description="Natural language question or phrase.",
        examples=["how do I get a refund for an order"],
    )
    top_k: int = Field(
        DEFAULT_TOP_K,
        ge=1,
        le=MAX_TOP_K,
        description=f"Number of results to return, between 1 and {MAX_TOP_K}.",
    )

    @field_validator("query")
    @classmethod
    def _reject_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("query must contain at least one visible character")
        return cleaned


class HitModel(BaseModel):
    doc_id: str
    title: str
    text: str
    score: float


class SearchResponse(BaseModel):
    query: str
    model: str
    top_k: int
    took_ms: float
    results: list[HitModel]


class HealthResponse(BaseModel):
    status: str
    model: str
    documents: int
    dimension: int


def create_app(service: SemanticSearch | None = None) -> FastAPI:
    """Build the app. Tests inject a service with a fake embedder."""
    state: SemanticSearch | None = service
    startup_error: str | None = None

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        nonlocal state, startup_error
        if state is None:
            try:
                state = SemanticSearch(
                    model_name=model_from_env(),
                    documents_path=Path(os.getenv("SEMANTIC_SEARCH_DOCS", DOCUMENTS_PATH)),
                    cache_dir=Path(os.getenv("SEMANTIC_SEARCH_CACHE", CACHE_DIR)),
                )
            except Exception as exc:  # keep the process up so /health can explain
                startup_error = f"{type(exc).__name__}: {exc}"
        yield

    app = FastAPI(
        title="Semantic Search API",
        version="1.0.0",
        description="Cosine similarity search over pre-embedded help centre documents.",
        lifespan=lifespan,
    )

    def ready_service() -> SemanticSearch:
        if state is None:
            raise HTTPException(
                status_code=503,
                detail=f"index is not ready: {startup_error or 'service not started'}",
            )
        if state.index_size == 0:
            raise HTTPException(status_code=503, detail="no documents are indexed")
        return state

    @app.get("/health", response_model=HealthResponse, summary="Service and index status")
    def health() -> HealthResponse:
        if state is None:
            return HealthResponse(
                status="degraded", model=model_from_env(), documents=0, dimension=0
            )
        return HealthResponse(
            status="ok" if state.index_size else "degraded",
            model=state.model_name,
            documents=state.index_size,
            dimension=state.index_dimension,
        )

    @app.post("/search", response_model=SearchResponse, summary="Semantic search")
    def search(payload: SearchRequest) -> SearchResponse:
        current = ready_service()
        try:
            result = current.search(payload.query, payload.top_k)
        except (InvalidQueryError, InvalidTopKError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except EmptyIndexError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ModelError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        return SearchResponse(
            query=result.query,
            model=result.model_name,
            top_k=payload.top_k,
            took_ms=round(result.latency_ms, 2),
            results=[
                HitModel(
                    doc_id=hit.document.id,
                    title=hit.document.title,
                    text=hit.document.text,
                    score=round(hit.score, 6),
                )
                for hit in result.hits
            ],
        )

    return app


app = create_app()
