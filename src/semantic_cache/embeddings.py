"""Embedding engine for converting text queries into unit-normalized vectors."""

from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

DEFAULT_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def preprocess_text(text: str) -> str:
    """Validate and normalize whitespace in an input query string.

    We intentionally preserve casing, punctuation, and function words (e.g., "not",
    "before", "nahi") because transformer attention layers rely on them to capture
    negation and intent nuances.
    """
    if not isinstance(text, str):
        raise TypeError(f"Expected str, got {type(text).__name__}.")

    cleaned = " ".join(text.split())
    if not cleaned:
        raise ValueError("Input text must be a non-empty string.")
    return cleaned


def normalize_vector(vector: np.ndarray) -> np.ndarray:
    """L2-normalize a 1D vector or 2D batch of vectors to unit length.

    For unit-length vectors, the dot product equals cosine similarity.
    """
    arr = np.asarray(vector, dtype=np.float32)

    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        if norm == 0.0:
            raise ValueError("Cannot normalize a zero-norm vector.")
        return (arr / norm).astype(np.float32)

    if arr.ndim == 2:
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        if np.any(norms == 0.0):
            raise ValueError("Cannot normalize a batch containing a zero-norm vector.")
        return (arr / norms).astype(np.float32)

    raise ValueError(f"Expected 1D or 2D array, got {arr.ndim}D.")


class EmbeddingEngine:
    """Wraps a SentenceTransformer model with explicit preprocessing and L2 normalization."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=device)
        dim = self.model.get_embedding_dimension()
        if dim is None:
            raise RuntimeError(f"Could not determine embedding dimension for {model_name}.")
        self.dimension: int = int(dim)

    def embed_text(self, text: str) -> np.ndarray:
        """Generate a single L2-normalized embedding vector of shape (dimension,)."""
        cleaned = preprocess_text(text)
        raw = self.model.encode(
            cleaned,
            convert_to_numpy=True,
            normalize_embeddings=False,
        )
        return normalize_vector(raw)

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        """Generate L2-normalized embedding vectors of shape (N, dimension)."""
        if not texts:
            raise ValueError("Input text list must not be empty.")
        cleaned = [preprocess_text(t) for t in texts]
        raw = self.model.encode(
            cleaned,
            convert_to_numpy=True,
            normalize_embeddings=False,
        )
        return normalize_vector(raw)

    def tokenize_debug(self, text: str) -> list[str]:
        """Return subword tokens produced by the model's tokenizer for inspection."""
        cleaned = preprocess_text(text)
        return list(self.model.tokenizer.tokenize(cleaned))

