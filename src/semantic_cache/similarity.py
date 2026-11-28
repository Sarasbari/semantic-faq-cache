"""NumPy-based cosine similarity and candidate ranking for M2."""

from __future__ import annotations

import numpy as np


def _validate_1d_pair(vec_a: np.ndarray, vec_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert inputs to 1D float32 arrays and verify matching dimensions."""
    a = np.asarray(vec_a, dtype=np.float32)
    b = np.asarray(vec_b, dtype=np.float32)

    if a.ndim != 1 or b.ndim != 1:
        raise ValueError(f"Expected 1D vectors, got shapes {a.shape} and {b.shape}.")
    if a.shape[0] != b.shape[0]:
        raise ValueError(f"Vector dimensions must match: {a.shape[0]} != {b.shape[0]}.")
    if a.shape[0] == 0:
        raise ValueError("Vectors must not be empty.")
    return a, b


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute exact cosine similarity between two 1D vectors: (a . b) / (||a|| * ||b||)."""
    a, b = _validate_1d_pair(vec_a, vec_b)
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0:
        raise ValueError("Cannot compute cosine similarity for a zero-norm vector.")

    sim = float(np.dot(a, b)) / (norm_a * norm_b)
    return float(np.clip(sim, -1.0, 1.0))


def dot_product_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute inner-product similarity for pre-normalized unit vectors."""
    a, b = _validate_1d_pair(vec_a, vec_b)
    sim = float(np.dot(a, b))
    return float(np.clip(sim, -1.0, 1.0))


def rank_candidates(
    query_vec: np.ndarray,
    corpus_vecs: np.ndarray,
    top_k: int = 2,
) -> list[tuple[int, float]]:
    """Rank unit-normalized corpus vectors against a unit-normalized query vector.

    Returns a list of (corpus_row_index, similarity_score) sorted descending.
    """
    q = np.asarray(query_vec, dtype=np.float32)
    corpus = np.asarray(corpus_vecs, dtype=np.float32)

    if q.ndim != 1:
        raise ValueError(f"Expected 1D query vector, got shape {q.shape}.")
    if corpus.ndim != 2:
        raise ValueError(f"Expected 2D corpus matrix, got shape {corpus.shape}.")
    if corpus.shape[0] == 0:
        raise ValueError("Corpus matrix must not be empty.")
    if corpus.shape[1] != q.shape[0]:
        raise ValueError(
            f"Dimension mismatch: corpus has {corpus.shape[1]}, query has {q.shape[0]}."
        )
    if top_k < 1 or top_k > corpus.shape[0]:
        raise ValueError(f"top_k must be between 1 and {corpus.shape[0]}, got {top_k}.")

    scores = np.clip(corpus @ q, -1.0, 1.0)
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [(int(idx), float(scores[idx])) for idx in top_indices]

