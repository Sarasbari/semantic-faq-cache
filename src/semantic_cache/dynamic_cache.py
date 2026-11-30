"""Version 2 Two-Tier Semantic Cache Manager (Approved FAQs + Dynamic Redis Cache)."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from semantic_cache.admission import AdmissionConfig, should_admit_to_cache
from semantic_cache.cache_manager import SAFE_FALLBACK_MESSAGE, _is_expired
from semantic_cache.decision_engine import DecisionConfig, DecisionEngine
from semantic_cache.embeddings import EmbeddingEngine
from semantic_cache.llm_provider import LLMProvider, LLMProviderError
from semantic_cache.redis_store import RedisVectorStore
from semantic_cache.vector_store import FaissVectorStore


@dataclass(frozen=True)
class DynamicCacheResponse:
    """Result of a Version 2 two-tier semantic cache lookup."""

    answer: str
    decision: Literal["hit", "miss"]
    cache_hit: bool
    matched_faq_id: str | None
    similarity: float
    source: Literal["semantic_cache", "dynamic_cache", "llm_fallback", "safe_fallback"]
    admitted_to_dynamic_cache: bool
    admission_reason: str
    total_ms: float
    total_tokens: int


class DynamicCacheManager:
    """Two-tier semantic cache:

    - Tier 1: Preloaded, human-approved FAQs (FaissVectorStore).
    - Tier 2: Dynamic LLM responses stored in RedisVectorStore with TTL & admission rules.
    """

    def __init__(
        self,
        faqs_path: str | Path = "data/faqs.json",
        embedding_engine: EmbeddingEngine | None = None,
        tier1_config: DecisionConfig | None = None,
        tier2_config: DecisionConfig | None = None,
        admission_config: AdmissionConfig | None = None,
        tier2_store: RedisVectorStore | None = None,
        llm_provider: LLMProvider | None = None,
        ttl_seconds: int = 3600,
    ) -> None:
        self.embedding_engine = embedding_engine or EmbeddingEngine()
        self.tier1_decision = DecisionEngine(tier1_config or DecisionConfig(similarity_threshold=0.75, min_margin=0.03))
        # Tier 2 uses a stricter similarity threshold for dynamic LLM reuse
        self.tier2_decision = DecisionEngine(tier2_config or DecisionConfig(similarity_threshold=0.85, min_margin=None))
        self.admission_config = admission_config or AdmissionConfig()
        self.llm_provider = llm_provider

        with open(faqs_path, encoding="utf-8") as f:
            raw_faqs = json.load(f)
        active_faqs = [faq for faq in raw_faqs if not _is_expired(faq.get("expires_at"))]
        if not active_faqs:
            raise ValueError("No active FAQs available for Tier 1.")

        self.tier1_store = FaissVectorStore(
            dimension=self.embedding_engine.dimension,
            model_name=self.embedding_engine.model_name,
        )
        faq_vectors = self.embedding_engine.embed_batch(
            [faq["canonical_question"] for faq in active_faqs]
        )
        self.tier1_store.add_items(faq_vectors, active_faqs)

        self.tier2_store = tier2_store or RedisVectorStore(
            dimension=self.embedding_engine.dimension,
            model_name=self.embedding_engine.model_name,
            index_name="dynamic_response_idx",
            prefix="dyn_cache",
            ttl_seconds=ttl_seconds,
        )

    def query(
        self,
        question: str,
        tenant_id: str = "ecommerce_default",
    ) -> DynamicCacheResponse:
        """Process a query through Tier 1 -> Tier 2 -> LLM fallback -> Admission."""
        t0 = time.perf_counter()
        q_vec = self.embedding_engine.embed_text(question)

        # Tier 1: Approved curated FAQs
        t1_candidates = self.tier1_store.search(q_vec, top_k=2, tenant_id=tenant_id)
        t1_res = self.tier1_decision.evaluate(question, t1_candidates)
        if t1_res.cache_hit and t1_res.approved_answer is not None:
            return DynamicCacheResponse(
                answer=t1_res.approved_answer,
                decision="hit",
                cache_hit=True,
                matched_faq_id=t1_res.matched_faq_id,
                similarity=t1_res.similarity,
                source="semantic_cache",
                admitted_to_dynamic_cache=False,
                admission_reason="tier1_hit",
                total_ms=(time.perf_counter() - t0) * 1000.0,
                total_tokens=0,
            )

        # Tier 2: Dynamic semantic response cache (Redis + TTL)
        t2_candidates = self.tier2_store.search(q_vec, top_k=2, tenant_id=tenant_id)
        t2_res = self.tier2_decision.evaluate(question, t2_candidates)
        if t2_res.cache_hit and t2_res.approved_answer is not None:
            return DynamicCacheResponse(
                answer=t2_res.approved_answer,
                decision="hit",
                cache_hit=True,
                matched_faq_id=t2_res.matched_faq_id,
                similarity=t2_res.similarity,
                source="dynamic_cache",
                admitted_to_dynamic_cache=False,
                admission_reason="tier2_hit",
                total_ms=(time.perf_counter() - t0) * 1000.0,
                total_tokens=0,
            )

        # Cache Miss -> Controlled LLM Fallback
        if self.llm_provider is None:
            return DynamicCacheResponse(
                answer=SAFE_FALLBACK_MESSAGE,
                decision="miss",
                cache_hit=False,
                matched_faq_id=None,
                similarity=t1_res.similarity,
                source="safe_fallback",
                admitted_to_dynamic_cache=False,
                admission_reason="no_llm_provider",
                total_ms=(time.perf_counter() - t0) * 1000.0,
                total_tokens=0,
            )

        try:
            llm_resp = self.llm_provider.generate(question)
        except LLMProviderError:
            return DynamicCacheResponse(
                answer=SAFE_FALLBACK_MESSAGE,
                decision="miss",
                cache_hit=False,
                matched_faq_id=None,
                similarity=t1_res.similarity,
                source="safe_fallback",
                admitted_to_dynamic_cache=False,
                admission_reason="llm_error",
                total_ms=(time.perf_counter() - t0) * 1000.0,
                total_tokens=0,
            )

        admit, reason = should_admit_to_cache(
            question=question,
            answer=llm_resp.answer,
            source="llm_fallback",
            config=self.admission_config,
        )
        if admit:
            q_hash = hashlib.sha256(question.strip().lower().encode("utf-8")).hexdigest()[:16]
            self.tier2_store.add_items(
                q_vec.reshape(1, -1),
                [
                    {
                        "faq_id": f"DYN_{q_hash}",
                        "tenant_id": tenant_id,
                        "category": "dynamic_response",
                        "version": "v2",
                        "canonical_question": question,
                        "approved_answer": llm_resp.answer,
                    }
                ],
            )

        return DynamicCacheResponse(
            answer=llm_resp.answer,
            decision="miss",
            cache_hit=False,
            matched_faq_id=None,
            similarity=t1_res.similarity,
            source="llm_fallback",
            admitted_to_dynamic_cache=admit,
            admission_reason=reason,
            total_ms=(time.perf_counter() - t0) * 1000.0,
            total_tokens=llm_resp.total_tokens,
        )

