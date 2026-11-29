"""Unit tests for M6 SemanticCacheManager and LLM fallback integration."""

import json
from pathlib import Path

import pytest

from semantic_cache.cache_manager import SAFE_FALLBACK_MESSAGE, SemanticCacheManager
from semantic_cache.decision_engine import DecisionConfig
from semantic_cache.embeddings import EmbeddingEngine
from semantic_cache.llm_provider import MockLLMProvider


@pytest.fixture(scope="module")
def shared_engine() -> EmbeddingEngine:
    return EmbeddingEngine()


def test_cache_hit_skips_llm_and_uses_zero_tokens(shared_engine: EmbeddingEngine) -> None:
    mock_llm = MockLLMProvider()
    manager = SemanticCacheManager(
        faqs_path="data/faqs.json",
        embedding_engine=shared_engine,
        decision_config=DecisionConfig(similarity_threshold=0.75, min_margin=0.03),
        llm_provider=mock_llm,
    )

    resp = manager.query("When will I get my refund after returning a product?")
    assert resp.decision == "hit"
    assert resp.cache_hit is True
    assert resp.matched_faq_id == "FAQ_REFUND_TIMELINE"
    assert resp.source == "semantic_cache"
    assert resp.total_tokens == 0
    assert resp.llm_ms == 0.0
    assert mock_llm.call_count == 0


def test_cache_miss_invokes_llm_and_does_not_mutate_index(shared_engine: EmbeddingEngine) -> None:
    mock_llm = MockLLMProvider()
    manager = SemanticCacheManager(
        faqs_path="data/faqs.json",
        embedding_engine=shared_engine,
        decision_config=DecisionConfig(similarity_threshold=0.75, min_margin=0.03),
        llm_provider=mock_llm,
    )
    initial_size = manager.vector_store.size

    resp = manager.query("Do you offer gift wrapping and personalized gift messages?")
    assert resp.decision == "miss"
    assert resp.cache_hit is False
    assert resp.matched_faq_id is None
    assert resp.source == "llm_fallback"
    assert resp.total_tokens > 0
    assert mock_llm.call_count == 1
    assert manager.vector_store.size == initial_size


def test_llm_provider_error_degrades_to_safe_fallback(shared_engine: EmbeddingEngine) -> None:
    failing_llm = MockLLMProvider(should_fail=True)
    manager = SemanticCacheManager(
        faqs_path="data/faqs.json",
        embedding_engine=shared_engine,
        decision_config=DecisionConfig(similarity_threshold=0.75, min_margin=0.03),
        llm_provider=failing_llm,
    )

    resp = manager.query("Do you offer gift wrapping?")
    assert resp.decision == "miss"
    assert resp.cache_hit is False
    assert resp.source == "safe_fallback"
    assert resp.answer == SAFE_FALLBACK_MESSAGE
    assert "llm_error=" in resp.reason


def test_expired_faqs_are_excluded_from_index(tmp_path: Path, shared_engine: EmbeddingEngine) -> None:
    faqs = [
        {
            "faq_id": "FAQ_EXPIRED",
            "category": "Offers",
            "canonical_question": "What is the Diwali sale discount?",
            "approved_answer": "Expired offer.",
            "language": "en",
            "version": "1.0",
            "expires_at": "2020-01-01T00:00:00Z",
        },
        {
            "faq_id": "FAQ_ACTIVE",
            "category": "Support",
            "canonical_question": "What are your customer support hours?",
            "approved_answer": "8 AM to 10 PM IST.",
            "language": "en",
            "version": "1.0",
            "expires_at": None,
        },
    ]
    faq_file = tmp_path / "faqs.json"
    faq_file.write_text(json.dumps(faqs), encoding="utf-8")

    manager = SemanticCacheManager(
        faqs_path=faq_file,
        embedding_engine=shared_engine,
        decision_config=DecisionConfig(similarity_threshold=0.75),
    )
    assert manager.vector_store.size == 1
    resp = manager.query("What is the Diwali sale discount?")
    assert resp.decision == "miss"
