"""Redis + RedisVL distributed vector store with TTL and multi-tenant isolation for M9."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
from redisvl.index import SearchIndex
from redisvl.query import VectorQuery
from redisvl.query.filter import Tag
from redisvl.schema import IndexSchema

from semantic_cache.vector_store import SearchCandidate, _extract_tenant_id


def build_redis_schema(
    index_name: str,
    prefix: str,
    dimension: int,
) -> IndexSchema:
    """Build a RedisVL IndexSchema with cosine vector field and tenant_id tag."""
    return IndexSchema.from_dict(
        {
            "index": {
                "name": index_name,
                "prefix": prefix,
                "storage_type": "hash",
            },
            "fields": [
                {"name": "faq_id", "type": "tag"},
                {"name": "tenant_id", "type": "tag"},
                {"name": "category", "type": "tag"},
                {"name": "version", "type": "tag"},
                {"name": "canonical_question", "type": "text"},
                {"name": "approved_answer", "type": "text"},
                {
                    "name": "embedding",
                    "type": "vector",
                    "attrs": {
                        "dims": dimension,
                        "distance_metric": "cosine",
                        "algorithm": "flat",
                        "datatype": "float32",
                    },
                },
            ],
        }
    )


class RedisVectorStore:
    """Distributed vector store backed by Redis + RedisVL with TTL and multi-tenancy."""

    def __init__(
        self,
        dimension: int,
        model_name: str,
        redis_url: str | None = None,
        index_name: str = "semantic_faq_idx",
        prefix: str = "faq",
        ttl_seconds: int | None = None,
        index: SearchIndex | None = None,
    ) -> None:
        if dimension <= 0:
            raise ValueError(f"dimension must be positive, got {dimension}.")
        if ttl_seconds is not None and ttl_seconds <= 0:
            raise ValueError(f"ttl_seconds must be positive, got {ttl_seconds}.")

        self.dimension = dimension
        self.model_name = model_name
        self.redis_url = redis_url or os.getenv("REDIS_URL", "redis://localhost:6379")
        self.prefix = prefix
        self.ttl_seconds = ttl_seconds

        if index is not None:
            self.index = index
        else:
            schema = build_redis_schema(index_name=index_name, prefix=prefix, dimension=dimension)
            self.index = SearchIndex(schema, redis_url=self.redis_url)
            self.index.create(overwrite=False)

    def add_items(self, embeddings: np.ndarray, records: list[dict[str, Any]]) -> list[str]:
        """Insert normalized embeddings and FAQ metadata into Redis with optional TTL."""
        vecs = np.ascontiguousarray(embeddings, dtype=np.float32)
        if vecs.ndim != 2 or vecs.shape[1] != self.dimension:
            raise ValueError(f"Expected embeddings of shape (N, {self.dimension}), got {vecs.shape}.")
        if len(records) != vecs.shape[0]:
            raise ValueError(f"Records ({len(records)}) must match vectors ({vecs.shape[0]}).")

        payload: list[dict[str, Any]] = []
        keys: list[str] = []
        for vec, rec in zip(vecs, records):
            tenant_id = _extract_tenant_id(rec)
            faq_id = str(rec["faq_id"])
            keys.append(f"{self.prefix}:{tenant_id}:{faq_id}")
            payload.append(
                {
                    "faq_id": faq_id,
                    "tenant_id": tenant_id,
                    "category": str(rec["category"]),
                    "version": str(rec.get("version", "1.0")),
                    "canonical_question": str(rec["canonical_question"]),
                    "approved_answer": str(rec["approved_answer"]),
                    "embedding": vec.tobytes(),
                }
            )

        return list(self.index.load(payload, keys=keys, ttl=self.ttl_seconds))

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 2,
        tenant_id: str | None = None,
    ) -> list[SearchCandidate]:
        """Query Redis for top-K candidates, optionally filtered by tenant_id."""
        q = np.ascontiguousarray(query_embedding, dtype=np.float32)
        if q.ndim != 1 or q.shape[0] != self.dimension:
            raise ValueError(f"Expected 1D query vector of length {self.dimension}, got {q.shape}.")

        filter_expr = Tag("tenant_id") == tenant_id if tenant_id is not None else None
        query = VectorQuery(
            vector=q.tolist(),
            vector_field_name="embedding",
            return_fields=[
                "faq_id",
                "tenant_id",
                "category",
                "version",
                "canonical_question",
                "approved_answer",
            ],
            num_results=top_k,
            filter_expression=filter_expr,
        )
        raw_results = self.index.query(query)

        candidates: list[SearchCandidate] = []
        for pos, row in enumerate(raw_results):
            # RediSearch returns cosine_distance = 1 - cosine_similarity
            distance = float(row.get("vector_distance", 1.0))
            similarity = float(np.clip(1.0 - distance, -1.0, 1.0))
            candidates.append(
                SearchCandidate(
                    faq_id=str(row["faq_id"]),
                    canonical_question=str(row["canonical_question"]),
                    approved_answer=str(row["approved_answer"]),
                    category=str(row["category"]),
                    version=str(row.get("version", "1.0")),
                    similarity=similarity,
                    index_position=pos,
                    tenant_id=str(row.get("tenant_id", "ecommerce_default")),
                )
            )
        return candidates

    def invalidate_faq(self, faq_id: str, tenant_id: str = "ecommerce_default") -> int:
        """Explicitly delete a single FAQ entry from Redis when policy changes."""
        key = f"{self.prefix}:{tenant_id}:{faq_id}"
        return int(self.index.client.delete(key))

