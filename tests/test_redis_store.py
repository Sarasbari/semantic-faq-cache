"""Unit tests for M9 multi-tenant isolation and RedisVectorStore."""

from unittest.mock import MagicMock

import numpy as np
import pytest

from semantic_cache.embeddings import normalize_vector
from semantic_cache.redis_store import RedisVectorStore, build_redis_schema
from semantic_cache.vector_store import FaissVectorStore


def test_faiss_multi_tenant_isolation() -> None:
    store = FaissVectorStore(dimension=3, model_name="test-model")
    vecs = normalize_vector(
        np.array(
            [
                [1.0, 0.0, 0.0],
                [0.99, 0.1, 0.0],
            ],
            dtype=np.float32,
        )
    )
    records = [
        {
            "faq_id": "FAQ_A",
            "canonical_question": "Tenant A question",
            "approved_answer": "Tenant A secret answer",
            "category": "Billing",
            "version": "1.0",
            "metadata": {"tenant_id": "tenant_a"},
        },
        {
            "faq_id": "FAQ_B",
            "canonical_question": "Tenant B question",
            "approved_answer": "Tenant B secret answer",
            "category": "Billing",
            "version": "1.0",
            "metadata": {"tenant_id": "tenant_b"},
        },
    ]
    store.add_items(vecs, records)

    query = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    results_b = store.search(query, top_k=2, tenant_id="tenant_b")
    assert len(results_b) == 1
    assert results_b[0].faq_id == "FAQ_B"
    assert results_b[0].tenant_id == "tenant_b"


def test_redis_schema_and_store_load_search_invalidate() -> None:
    schema = build_redis_schema("test_idx", "faq", dimension=3)
    assert schema.index.name == "test_idx"

    mock_index = MagicMock()
    mock_index.load.return_value = ["faq:tenant_a:FAQ_1"]
    mock_index.query.return_value = [
        {
            "faq_id": "FAQ_1",
            "tenant_id": "tenant_a",
            "category": "Refund",
            "version": "1.0",
            "canonical_question": "When will I get my refund?",
            "approved_answer": "5-7 business days.",
            "vector_distance": "0.12",  # similarity = 1 - 0.12 = 0.88
        }
    ]
    mock_index.client.delete.return_value = 1

    store = RedisVectorStore(
        dimension=3,
        model_name="test-model",
        ttl_seconds=3600,
        index=mock_index,
    )

    vecs = normalize_vector(np.array([[1.0, 0.0, 0.0]], dtype=np.float32))
    keys = store.add_items(
        vecs,
        [
            {
                "faq_id": "FAQ_1",
                "canonical_question": "When will I get my refund?",
                "approved_answer": "5-7 business days.",
                "category": "Refund",
                "metadata": {"tenant_id": "tenant_a"},
            }
        ],
    )
    assert keys == ["faq:tenant_a:FAQ_1"]
    mock_index.load.assert_called_once()
    assert mock_index.load.call_args.kwargs["ttl"] == 3600

    results = store.search(vecs[0], top_k=2, tenant_id="tenant_a")
    assert len(results) == 1
    assert results[0].faq_id == "FAQ_1"
    assert results[0].tenant_id == "tenant_a"
    assert results[0].similarity == pytest.approx(0.88, abs=1e-6)

    deleted = store.invalidate_faq("FAQ_1", tenant_id="tenant_a")
    assert deleted == 1
    mock_index.client.delete.assert_called_once_with("faq:tenant_a:FAQ_1")

