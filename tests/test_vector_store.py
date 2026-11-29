"""Unit tests for the M3 FAISS Vector Store."""

import json

import numpy as np
import pytest

from semantic_cache.embeddings import normalize_vector
from semantic_cache.similarity import rank_candidates
from semantic_cache.vector_store import FaissVectorStore


def _make_record(faq_id: str, question: str = "Q", answer: str = "A") -> dict:
    return {
        "faq_id": faq_id,
        "canonical_question": question,
        "approved_answer": answer,
        "category": "Test",
        "version": "1.0",
    }


def test_add_and_search_maps_non_sequential_faq_ids() -> None:
    store = FaissVectorStore(dimension=3, model_name="test-model")
    vecs = normalize_vector(
        np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.8, 0.6, 0.0],
            ],
            dtype=np.float32,
        )
    )
    records = [
        _make_record("FAQ_ALPHA", "Alpha Q", "Alpha A"),
        _make_record("FAQ_BETA", "Beta Q", "Beta A"),
        _make_record("FAQ_GAMMA", "Gamma Q", "Gamma A"),
    ]
    store.add_items(vecs, records)
    assert store.size == 3

    query = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    results = store.search(query, top_k=2)

    assert len(results) == 2
    assert results[0].faq_id == "FAQ_BETA"
    assert results[0].index_position == 1
    assert results[0].approved_answer == "Beta A"
    assert np.isclose(results[0].similarity, 1.0, atol=1e-6)

    assert results[1].faq_id == "FAQ_GAMMA"
    assert results[1].index_position == 2
    assert np.isclose(results[1].similarity, 0.6, atol=1e-6)


def test_faiss_search_matches_numpy_rank_candidates() -> None:
    rng = np.random.default_rng(123)
    corpus = normalize_vector(rng.standard_normal((30, 384)).astype(np.float32))
    query = normalize_vector(rng.standard_normal(384).astype(np.float32))
    records = [_make_record(f"FAQ_{i:02d}") for i in range(30)]

    store = FaissVectorStore(dimension=384, model_name="test-model")
    store.add_items(corpus, records)

    faiss_top2 = store.search(query, top_k=2)
    numpy_top2 = rank_candidates(query, corpus, top_k=2)

    assert len(faiss_top2) == len(numpy_top2) == 2
    for fc, (np_idx, np_score) in zip(faiss_top2, numpy_top2):
        assert fc.index_position == np_idx
        assert fc.faq_id == f"FAQ_{np_idx:02d}"
        assert np.isclose(fc.similarity, np_score, atol=1e-5)


def test_search_on_real_faqs_json_schema() -> None:
    with open("data/faqs.json") as f:
        faqs = json.load(f)
    rng = np.random.default_rng(7)
    vecs = normalize_vector(rng.standard_normal((len(faqs), 384)).astype(np.float32))

    store = FaissVectorStore(dimension=384, model_name="test-model")
    store.add_items(vecs, faqs)
    assert store.size == 30

    results = store.search(vecs[5], top_k=2)
    assert results[0].faq_id == faqs[5]["faq_id"]
    assert results[0].approved_answer == faqs[5]["approved_answer"]


def test_vector_store_validation_errors() -> None:
    with pytest.raises(ValueError):
        FaissVectorStore(dimension=0, model_name="test-model")
    with pytest.raises(ValueError):
        FaissVectorStore(dimension=384, model_name="   ")

    store = FaissVectorStore(dimension=3, model_name="test-model")
    with pytest.raises(RuntimeError):
        store.search(np.array([1.0, 0.0, 0.0], dtype=np.float32))

    with pytest.raises(ValueError):
        store.add_items(np.ones((2, 4), dtype=np.float32), [_make_record("A"), _make_record("B")])
    with pytest.raises(ValueError):
        store.add_items(np.ones((2, 3), dtype=np.float32), [_make_record("A")])

    store.add_items(np.eye(2, 3, dtype=np.float32), [_make_record("A"), _make_record("B")])
    with pytest.raises(ValueError):
        store.search(np.array([1.0, 0.0], dtype=np.float32))
    with pytest.raises(ValueError):
        store.search(np.array([1.0, 0.0, 0.0], dtype=np.float32), top_k=0)

