"""Unit tests for the M1 Embedding Engine."""

import numpy as np
import pytest

from semantic_cache.embeddings import (
    DEFAULT_MODEL_NAME,
    EmbeddingEngine,
    normalize_vector,
    preprocess_text,
)


@pytest.fixture(scope="module")
def engine() -> EmbeddingEngine:
    return EmbeddingEngine(model_name=DEFAULT_MODEL_NAME)


def test_preprocess_text_collapses_whitespace() -> None:
    assert preprocess_text("  When will   my refund\narrive?  ") == "When will my refund arrive?"


@pytest.mark.parametrize("bad_input", ["", "   ", "\n\t"])
def test_preprocess_text_rejects_empty(bad_input: str) -> None:
    with pytest.raises(ValueError):
        preprocess_text(bad_input)


def test_preprocess_text_rejects_non_string() -> None:
    with pytest.raises(TypeError):
        preprocess_text(123)  # type: ignore[arg-type]


def test_normalize_vector_1d_and_2d() -> None:
    v = np.array([3.0, 4.0], dtype=np.float32)
    normed = normalize_vector(v)
    assert normed.dtype == np.float32
    assert np.isclose(np.linalg.norm(normed), 1.0, atol=1e-6)
    assert np.allclose(normed, [0.6, 0.8], atol=1e-6)

    batch = np.array([[3.0, 4.0], [0.0, 5.0]], dtype=np.float32)
    normed_batch = normalize_vector(batch)
    assert normed_batch.shape == (2, 2)
    assert np.allclose(np.linalg.norm(normed_batch, axis=1), [1.0, 1.0], atol=1e-6)


def test_normalize_vector_rejects_zero_norm() -> None:
    with pytest.raises(ValueError):
        normalize_vector(np.zeros(4, dtype=np.float32))

    with pytest.raises(ValueError):
        normalize_vector(np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.float32))


def test_embedding_shape_dtype_and_unit_norm(engine: EmbeddingEngine) -> None:
    vec = engine.embed_text("When will I receive my refund?")
    assert vec.shape == (384,)
    assert vec.dtype == np.float32
    assert np.isclose(np.linalg.norm(vec), 1.0, atol=1e-5)


def test_embed_batch_matches_single(engine: EmbeddingEngine) -> None:
    queries = [
        "When will I receive my refund?",
        "Refund kab tak milega?",
        "वापसी के बाद रिफंड कितने दिनों में मिलता है?",
    ]
    batch_vecs = engine.embed_batch(queries)
    assert batch_vecs.shape == (3, 384)
    assert batch_vecs.dtype == np.float32
    assert np.allclose(np.linalg.norm(batch_vecs, axis=1), np.ones(3), atol=1e-5)

    single_vec = engine.embed_text(queries[0])
    assert np.allclose(batch_vecs[0], single_vec, atol=1e-5)


def test_embed_batch_rejects_empty_list(engine: EmbeddingEngine) -> None:
    with pytest.raises(ValueError):
        engine.embed_batch([])


def test_manual_normalization_matches_sentence_transformers(engine: EmbeddingEngine) -> None:
    text = "Can I cancel my order before it has been shipped?"
    ours = engine.embed_text(text)
    lib_normed = engine.model.encode(text, convert_to_numpy=True, normalize_embeddings=True)
    assert np.allclose(ours, lib_normed, atol=1e-5)

