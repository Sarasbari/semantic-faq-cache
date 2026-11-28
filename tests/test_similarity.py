"""Unit tests for the M2 Similarity Engine."""

import numpy as np
import pytest

from semantic_cache.embeddings import normalize_vector
from semantic_cache.similarity import (
    cosine_similarity,
    dot_product_similarity,
    rank_candidates,
)


def test_cosine_similarity_identical_orthogonal_opposite() -> None:
    a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    b = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    c = np.array([-1.0, 0.0, 0.0], dtype=np.float32)

    assert np.isclose(cosine_similarity(a, a), 1.0, atol=1e-6)
    assert np.isclose(cosine_similarity(a, b), 0.0, atol=1e-6)
    assert np.isclose(cosine_similarity(a, c), -1.0, atol=1e-6)


def test_cosine_similarity_is_scale_invariant() -> None:
    a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    b = np.array([2.0, 4.0, 6.0], dtype=np.float32)
    assert np.isclose(cosine_similarity(a, b), 1.0, atol=1e-6)


def test_cosine_matches_dot_product_on_normalized_vectors() -> None:
    rng = np.random.default_rng(42)
    raw_a = rng.standard_normal(384).astype(np.float32)
    raw_b = rng.standard_normal(384).astype(np.float32)

    norm_a = normalize_vector(raw_a)
    norm_b = normalize_vector(raw_b)

    cos_sim = cosine_similarity(raw_a, raw_b)
    dot_sim = dot_product_similarity(norm_a, norm_b)
    assert np.isclose(cos_sim, dot_sim, atol=1e-6)


def test_similarity_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        cosine_similarity(np.zeros(3), np.array([1.0, 0.0, 0.0]))
    with pytest.raises(ValueError):
        cosine_similarity(np.array([1.0, 2.0]), np.array([1.0, 2.0, 3.0]))
    with pytest.raises(ValueError):
        dot_product_similarity(np.ones((2, 2)), np.ones(2))


def test_rank_candidates_returns_sorted_top_k() -> None:
    corpus = normalize_vector(
        np.array(
            [
                [1.0, 0.0, 0.0],   # idx 0: orthogonal
                [0.8, 0.6, 0.0],   # idx 1: sim = 0.6 with [0, 1, 0]
                [0.0, 1.0, 0.0],   # idx 2: exact match = 1.0
                [-1.0, 0.0, 0.0],  # idx 3: orthogonal
            ],
            dtype=np.float32,
        )
    )
    query = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    top2 = rank_candidates(query, corpus, top_k=2)

    assert len(top2) == 2
    assert top2[0][0] == 2 and np.isclose(top2[0][1], 1.0, atol=1e-6)
    assert top2[1][0] == 1 and np.isclose(top2[1][1], 0.6, atol=1e-6)


def test_rank_candidates_rejects_invalid_top_k_or_shapes() -> None:
    corpus = np.eye(3, dtype=np.float32)
    query = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    with pytest.raises(ValueError):
        rank_candidates(query, corpus, top_k=0)
    with pytest.raises(ValueError):
        rank_candidates(query, corpus, top_k=4)
    with pytest.raises(ValueError):
        rank_candidates(np.array([1.0, 0.0]), corpus, top_k=2)

