"""End-to-end Version 1 Semantic FAQ Cache Manager for M6."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from semantic_cache.decision_engine import DecisionConfig, DecisionEngine
from semantic_cache.embeddings import EmbeddingEngine
from semantic_cache.llm_provider import LLMProvider, LLMProviderError
from semantic_cache.vector_store import FaissVectorStore

SAFE_FALLBACK_MESSAGE = (
    "I'm unable to find a verified policy answer for your question right now. "
    "Please contact our customer support team (8:00 AM - 10:00 PM IST) for help."
)


@dataclass(frozen=True)
class CacheResponse:
    """Complete result and telemetry for a single semantic FAQ cache query."""

    answer: str
    decision: Literal["hit", "miss"]
    cache_hit: bool
    matched_faq_id: str | None
    similarity: float
    margin: float | None
    reason: str
    source: Literal["semantic_cache", "llm_fallback", "safe_fallback"]
    embedding_ms: float
    search_ms: float
    decision_ms: float
    llm_ms: float
    total_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


def _is_expired(expires_at: str | None, now: datetime | None = None) -> bool:
    """Return True if an ISO-8601 expiration timestamp is in the past."""
    if not expires_at:
        return False
    ref = now or datetime.now(timezone.utc)
    parsed = datetime.fromisoformat(expires_at.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed <= ref


class SemanticCacheManager:
    """Coordinates embedding, FAISS retrieval, safety decisions, and LLM fallback.

    Version 1 invariant: uses a preloaded, human-approved FAQ index. Cache misses
    invoke the controlled fallback and never auto-insert responses into FAISS.
    """

    def __init__(
        self,
        faqs_path: str | Path = "data/faqs.json",
        embedding_engine: EmbeddingEngine | None = None,
        decision_config: DecisionConfig | None = None,
        llm_provider: LLMProvider | None = None,
        top_k: int = 2,
    ) -> None:
        self.embedding_engine = embedding_engine or EmbeddingEngine()
        self.decision_engine = DecisionEngine(decision_config)
        self.llm_provider = llm_provider
        self.top_k = top_k

        with open(faqs_path, encoding="utf-8") as f:
            raw_faqs: list[dict] = json.load(f)

        active_faqs = [faq for faq in raw_faqs if not _is_expired(faq.get("expires_at"))]
        if not active_faqs:
            raise ValueError("No active (non-expired) FAQs available to index.")

        self.vector_store = FaissVectorStore(
            dimension=self.embedding_engine.dimension,
            model_name=self.embedding_engine.model_name,
        )
        faq_vectors = self.embedding_engine.embed_batch(
            [faq["canonical_question"] for faq in active_faqs]
        )
        self.vector_store.add_items(faq_vectors, active_faqs)

    def query(self, question: str) -> CacheResponse:
        """Process a customer question through the semantic cache and fallback pipeline."""
        total_t0 = time.perf_counter()

        emb_t0 = time.perf_counter()
        q_vec = self.embedding_engine.embed_text(question)
        embedding_ms = (time.perf_counter() - emb_t0) * 1000.0

        search_t0 = time.perf_counter()
        candidates = self.vector_store.search(q_vec, top_k=self.top_k)
        search_ms = (time.perf_counter() - search_t0) * 1000.0

        dec_t0 = time.perf_counter()
        decision_res = self.decision_engine.evaluate(question, candidates)
        decision_ms = (time.perf_counter() - dec_t0) * 1000.0

        if decision_res.cache_hit and decision_res.approved_answer is not None:
            total_ms = (time.perf_counter() - total_t0) * 1000.0
            return CacheResponse(
                answer=decision_res.approved_answer,
                decision="hit",
                cache_hit=True,
                matched_faq_id=decision_res.matched_faq_id,
                similarity=decision_res.similarity,
                margin=decision_res.margin,
                reason=decision_res.reason,
                source="semantic_cache",
                embedding_ms=embedding_ms,
                search_ms=search_ms,
                decision_ms=decision_ms,
                llm_ms=0.0,
                total_ms=total_ms,
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
            )

        # Cache miss -> controlled fallback (never auto-inserted into FAQ index)
        if self.llm_provider is not None:
            try:
                llm_resp = self.llm_provider.generate(question)
                total_ms = (time.perf_counter() - total_t0) * 1000.0
                return CacheResponse(
                    answer=llm_resp.answer,
                    decision="miss",
                    cache_hit=False,
                    matched_faq_id=None,
                    similarity=decision_res.similarity,
                    margin=decision_res.margin,
                    reason=decision_res.reason,
                    source="llm_fallback",
                    embedding_ms=embedding_ms,
                    search_ms=search_ms,
                    decision_ms=decision_ms,
                    llm_ms=llm_resp.latency_ms,
                    total_ms=total_ms,
                    prompt_tokens=llm_resp.prompt_tokens,
                    completion_tokens=llm_resp.completion_tokens,
                    total_tokens=llm_resp.total_tokens,
                )
            except LLMProviderError as exc:
                total_ms = (time.perf_counter() - total_t0) * 1000.0
                return CacheResponse(
                    answer=SAFE_FALLBACK_MESSAGE,
                    decision="miss",
                    cache_hit=False,
                    matched_faq_id=None,
                    similarity=decision_res.similarity,
                    margin=decision_res.margin,
                    reason=f"{decision_res.reason}; llm_error={exc}",
                    source="safe_fallback",
                    embedding_ms=embedding_ms,
                    search_ms=search_ms,
                    decision_ms=decision_ms,
                    llm_ms=0.0,
                    total_ms=total_ms,
                    prompt_tokens=0,
                    completion_tokens=0,
                    total_tokens=0,
                )

        total_ms = (time.perf_counter() - total_t0) * 1000.0
        return CacheResponse(
            answer=SAFE_FALLBACK_MESSAGE,
            decision="miss",
            cache_hit=False,
            matched_faq_id=None,
            similarity=decision_res.similarity,
            margin=decision_res.margin,
            reason=decision_res.reason,
            source="safe_fallback",
            embedding_ms=embedding_ms,
            search_ms=search_ms,
            decision_ms=decision_ms,
            llm_ms=0.0,
            total_ms=total_ms,
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
        )

