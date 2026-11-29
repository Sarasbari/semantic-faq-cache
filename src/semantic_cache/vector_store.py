"""FAISS vector store wrapper with explicit FAQ metadata mapping for M3."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import faiss
import numpy as np


@dataclass(frozen=True)
class SearchCandidate:
    """Represents a single retrieved FAQ candidate and its similarity score."""

    faq_id: str
    canonical_question: str
    approved_answer: str
    category: str
    version: str
    similarity: float
    index_position: int


class FaissVectorStore:
    """Exact inner-product vector store backed by faiss.IndexFlatIP.

    Maintains an explicit mapping from FAISS integer row positions to FAQ
    records so business FAQ IDs are never conflated with vector index positions.
    """

    def __init__(self, dimension: int, model_name: str) -> None:
        if dimension <= 0:
            raise ValueError(f"dimension must be positive, got {dimension}.")
        if not model_name.strip():
            raise ValueError("model_name must be a non-empty string.")

        self.dimension = dimension
        self.model_name = model_name
        self.index = faiss.IndexFlatIP(dimension)
        self._records: list[dict[str, Any]] = []

    @property
    def size(self) -> int:
        """Return the number of indexed FAQ vectors."""
        return int(self.index.ntotal)

    def add_items(self, embeddings: np.ndarray, records: list[dict[str, Any]]) -> None:
        """Insert normalized embeddings and their corresponding FAQ metadata records."""
        vecs = np.ascontiguousarray(embeddings, dtype=np.float32)

        if vecs.ndim != 2 or vecs.shape[1] != self.dimension:
            raise ValueError(
                f"Expected embeddings of shape (N, {self.dimension}), got {vecs.shape}."
            )
        if vecs.shape[0] == 0:
            raise ValueError("Cannot add empty embeddings batch.")
        if len(records) != vecs.shape[0]:
            raise ValueError(
                f"Number of records ({len(records)}) must match vectors ({vecs.shape[0]})."
            )

        self.index.add(vecs)
        self._records.extend(records)

    def search(self, query_embedding: np.ndarray, top_k: int = 2) -> list[SearchCandidate]:
        """Search for the top-K nearest FAQ candidates for a normalized query vector."""
        if self.size == 0:
            raise RuntimeError("Vector store is empty. Add FAQ items before searching.")
        if top_k < 1:
            raise ValueError(f"top_k must be at least 1, got {top_k}.")

        q = np.ascontiguousarray(query_embedding, dtype=np.float32)
        if q.ndim != 1 or q.shape[0] != self.dimension:
            raise ValueError(
                f"Expected 1D query vector of length {self.dimension}, got shape {q.shape}."
            )

        k = min(top_k, self.size)
        scores, indices = self.index.search(q.reshape(1, self.dimension), k)

        candidates: list[SearchCandidate] = []
        for idx, score in zip(indices[0], scores[0]):
            if idx < 0:
                continue
            record = self._records[int(idx)]
            candidates.append(
                SearchCandidate(
                    faq_id=record["faq_id"],
                    canonical_question=record["canonical_question"],
                    approved_answer=record["approved_answer"],
                    category=record["category"],
                    version=record.get("version", "1.0"),
                    similarity=float(np.clip(score, -1.0, 1.0)),
                    index_position=int(idx),
                )
            )
        return candidates

