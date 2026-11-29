"""FastAPI service exposing the Semantic FAQ Cache for M7."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from semantic_cache.cache_manager import SemanticCacheManager
from semantic_cache.decision_engine import DecisionConfig
from semantic_cache.llm_provider import (
    LLMProvider,
    MockLLMProvider,
    OllamaProvider,
    OpenAICompatibleProvider,
)
from semantic_cache.logging_config import StructuredLogger


class QueryRequest(BaseModel):
    """Validated incoming query payload."""

    question: str = Field(..., min_length=1, max_length=1000)

    @field_validator("question")
    @classmethod
    def must_not_be_blank(cls, v: str) -> str:
        cleaned = " ".join(v.split())
        if not cleaned:
            raise ValueError("question must not be blank.")
        return cleaned


class QueryResponse(BaseModel):
    """Consumer-safe API response hiding internal index/guard details."""

    answer: str
    decision: Literal["hit", "miss"]
    cache_hit: bool
    matched_faq_id: str | None
    similarity: float
    latency_ms: float


class HealthResponse(BaseModel):
    """Service health and configuration summary."""

    status: str
    indexed_faqs: int
    embedding_model: str
    llm_provider: str


def build_llm_provider_from_env() -> LLMProvider:
    """Instantiate the configured LLM fallback provider from environment variables."""
    provider_name = os.getenv("LLM_PROVIDER", "mock").strip().lower()
    if provider_name == "ollama":
        return OllamaProvider()
    if provider_name == "openai":
        return OpenAICompatibleProvider()
    return MockLLMProvider()


def build_decision_config_from_env() -> DecisionConfig:
    """Build DecisionConfig from environment variables with safe defaults."""
    threshold = float(os.getenv("SIMILARITY_THRESHOLD", "0.75"))
    raw_margin = os.getenv("MIN_MARGIN", "0.03").strip()
    min_margin = float(raw_margin) if raw_margin else None
    enable_polarity = os.getenv("ENABLE_POLARITY_GUARD", "true").strip().lower() == "true"
    return DecisionConfig(
        similarity_threshold=threshold,
        min_margin=min_margin,
        enable_polarity_guard=enable_polarity,
    )


def create_app(
    cache_manager: SemanticCacheManager | None = None,
    structured_logger: StructuredLogger | None = None,
) -> FastAPI:
    """Create the FastAPI app with optional dependency overrides for testing."""

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        load_dotenv()
        if not hasattr(app_instance.state, "cache_manager") or app_instance.state.cache_manager is None:
            app_instance.state.cache_manager = cache_manager or SemanticCacheManager(
                faqs_path="data/faqs.json",
                decision_config=build_decision_config_from_env(),
                llm_provider=build_llm_provider_from_env(),
            )
            # Warm up embedding & FAISS path at startup
            _ = app_instance.state.cache_manager.embedding_engine.embed_text("warmup")
        if not hasattr(app_instance.state, "logger") or app_instance.state.logger is None:
            app_instance.state.logger = structured_logger or StructuredLogger()
        yield

    app = FastAPI(
        title="Semantic FAQ Cache API",
        version="1.0.0",
        description="Semantic FAQ caching service with FAISS retrieval, safety guards, and LLM fallback.",
        lifespan=lifespan,
    )
    app.state.cache_manager = cache_manager
    app.state.logger = structured_logger

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        manager: SemanticCacheManager | None = app.state.cache_manager
        if manager is None:
            raise HTTPException(status_code=503, detail="Cache manager not initialized.")
        provider_name = (
            type(manager.llm_provider).__name__ if manager.llm_provider is not None else "none"
        )
        return HealthResponse(
            status="ok",
            indexed_faqs=manager.vector_store.size,
            embedding_model=manager.embedding_engine.model_name,
            llm_provider=provider_name,
        )

    @app.post("/query", response_model=QueryResponse)
    def query_faq(payload: QueryRequest) -> QueryResponse:
        manager: SemanticCacheManager | None = app.state.cache_manager
        logger: StructuredLogger | None = app.state.logger
        if manager is None:
            raise HTTPException(status_code=503, detail="Cache manager not initialized.")

        result = manager.query(payload.question)
        if logger is not None:
            logger.log_query(payload.question, result)

        return QueryResponse(
            answer=result.answer,
            decision=result.decision,
            cache_hit=result.cache_hit,
            matched_faq_id=result.matched_faq_id,
            similarity=round(result.similarity, 4),
            latency_ms=round(result.total_ms, 2),
        )

    return app


app = create_app()

