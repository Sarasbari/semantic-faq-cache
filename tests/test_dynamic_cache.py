"""Unit and live Redis integration tests for Version 2 Dynamic Semantic Response Cache."""

import socket
import time

import pytest

from semantic_cache.admission import should_admit_to_cache
from semantic_cache.dynamic_cache import DynamicCacheManager
from semantic_cache.embeddings import EmbeddingEngine
from semantic_cache.llm_provider import MockLLMProvider
from semantic_cache.redis_store import RedisVectorStore


def _redis_is_up() -> bool:
    s = socket.socket()
    s.settimeout(0.5)
    try:
        s.connect(("127.0.0.1", 6379))
        return True
    except OSError:
        return False
    finally:
        s.close()


def test_admission_rules_reject_pii_and_short_answers() -> None:
    ok, reason = should_admit_to_cache(
        "Do you offer gift wrapping?",
        "Yes, gift wrapping is available at checkout for ₹49.",
        "llm_fallback",
    )
    assert ok is True and reason == "admitted"

    bad_pii, reason_pii = should_admit_to_cache(
        "Track my order ORD-123456 please",
        "Your order is being processed.",
        "llm_fallback",
    )
    assert bad_pii is False and reason_pii == "pii_detected_in_question"

    bad_src, reason_src = should_admit_to_cache(
        "Gift wrapping?",
        "Fallback message here.",
        "safe_fallback",
    )
    assert bad_src is False and reason_src == "ineligible_source:safe_fallback"


@pytest.mark.skipif(not _redis_is_up(), reason="Live Redis Stack not running on 6379")
def test_v2_two_tier_flow_with_live_redis_and_ttl() -> None:
    eng = EmbeddingEngine()
    llm = MockLLMProvider()
    tier2 = RedisVectorStore(
        dimension=eng.dimension,
        model_name=eng.model_name,
        redis_url="redis://localhost:6379",
        index_name="test_v2_dyn_idx",
        prefix="test_v2_dyn",
        ttl_seconds=3,
    )
    try:
        mgr = DynamicCacheManager(
            faqs_path="data/faqs.json",
            embedding_engine=eng,
            tier2_store=tier2,
            llm_provider=llm,
        )

        # 1. Tier 1 Approved FAQ hit -> skips LLM and skips Tier 2
        r1 = mgr.query("When will I get my refund after returning a product?")
        assert r1.cache_hit is True
        assert r1.source == "semantic_cache"
        assert r1.matched_faq_id == "FAQ_REFUND_TIMELINE"
        assert llm.call_count == 0

        # 2. Out-of-scope query -> Miss -> LLM -> Admitted to Tier 2
        r2 = mgr.query("Do you offer gift wrapping and personalized gift notes?")
        assert r2.cache_hit is False
        assert r2.source == "llm_fallback"
        assert r2.admitted_to_dynamic_cache is True
        assert llm.call_count == 1

        # 3. Repeat paraphrase -> Tier 2 Dynamic Cache Hit -> 0 LLM calls!
        r3 = mgr.query("Do you provide gift wrapping and personalized gift messages?")
        assert r3.cache_hit is True
        assert r3.source == "dynamic_cache"
        assert r3.total_tokens == 0
        assert llm.call_count == 1  # unchanged!

        # 4. PII query -> Miss -> LLM -> NOT admitted to Tier 2
        r4 = mgr.query("Where is my order ORD-998877?")
        assert r4.admitted_to_dynamic_cache is False
        assert r4.admission_reason == "pii_detected_in_question"
        assert llm.call_count == 2

        # 5. Wait for TTL (3s) -> Tier 2 entry expires automatically
        time.sleep(3.5)
        r5 = mgr.query("Do you provide gift wrapping and personalized gift messages?")
        assert r5.cache_hit is False
        assert r5.source == "llm_fallback"
        assert llm.call_count == 3
    finally:
        tier2.index.delete(drop=True)

