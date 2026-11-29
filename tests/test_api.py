"""Unit tests for M7 FastAPI endpoints and PII log redaction."""

from pathlib import Path

from fastapi.testclient import TestClient

from semantic_cache.api import create_app
from semantic_cache.cache_manager import SemanticCacheManager
from semantic_cache.decision_engine import DecisionConfig
from semantic_cache.embeddings import EmbeddingEngine
from semantic_cache.llm_provider import MockLLMProvider
from semantic_cache.logging_config import StructuredLogger, redact_pii


def test_redact_pii_masks_email_phone_and_order_id() -> None:
    raw = "My email is user.name@example.com, phone +91 9876543210, order ORD-123456."
    redacted = redact_pii(raw)
    assert "user.name@example.com" not in redacted
    assert "9876543210" not in redacted
    assert "ORD-123456" not in redacted
    assert "[EMAIL]" in redacted
    assert "[PHONE]" in redacted
    assert "[ORDER_ID]" in redacted


def test_api_health_and_query_hit_miss_and_validation(tmp_path: Path) -> None:
    engine = EmbeddingEngine()
    manager = SemanticCacheManager(
        faqs_path="data/faqs.json",
        embedding_engine=engine,
        decision_config=DecisionConfig(similarity_threshold=0.75, min_margin=0.03),
        llm_provider=MockLLMProvider(),
    )
    log_file = tmp_path / "requests.jsonl"
    app = create_app(cache_manager=manager, structured_logger=StructuredLogger(log_file))

    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        health_data = health_resp.json()
        assert health_data["status"] == "ok"
        assert health_data["indexed_faqs"] == 30
        assert health_data["llm_provider"] == "MockLLMProvider"

        # Cache hit
        hit_resp = client.post(
            "/query",
            json={"question": "When will I get my refund after returning a product?"},
        )
        assert hit_resp.status_code == 200
        hit_data = hit_resp.json()
        assert hit_data["decision"] == "hit"
        assert hit_data["cache_hit"] is True
        assert hit_data["matched_faq_id"] == "FAQ_REFUND_TIMELINE"
        assert "margin" not in hit_data  # internal details hidden

        # Cache miss with PII in question
        miss_resp = client.post(
            "/query",
            json={"question": "Do you offer gift wrapping for order ORD-998877?"},
        )
        assert miss_resp.status_code == 200
        miss_data = miss_resp.json()
        assert miss_data["decision"] == "miss"
        assert miss_data["cache_hit"] is False
        assert miss_data["matched_faq_id"] is None

        # Blank input -> 422 validation error
        bad_resp = client.post("/query", json={"question": "   "})
        assert bad_resp.status_code == 422

    logged_text = log_file.read_text(encoding="utf-8")
    assert "ORD-998877" not in logged_text
    assert "[ORDER_ID]" in logged_text

