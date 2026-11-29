"""Application-level Decision Engine independent of the vector database."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from semantic_cache.guards import check_polarity_mismatch
from semantic_cache.vector_store import SearchCandidate


@dataclass(frozen=True)
class DecisionConfig:
    """Configurable thresholds and safety rules for cache hit/miss decisions."""

    similarity_threshold: float = 0.80
    min_margin: float | None = None
    enable_polarity_guard: bool = True

    def __post_init__(self) -> None:
        if not 0.0 <= self.similarity_threshold <= 1.0:
            raise ValueError(
                f"similarity_threshold must be in [0.0, 1.0], got {self.similarity_threshold}."
            )
        if self.min_margin is not None and self.min_margin < 0.0:
            raise ValueError(f"min_margin must be >= 0.0, got {self.min_margin}.")


@dataclass(frozen=True)
class DecisionResult:
    """Outcome of evaluating retrieved FAQ candidates against safety rules."""

    decision: Literal["hit", "miss"]
    cache_hit: bool
    matched_faq_id: str | None
    approved_answer: str | None
    similarity: float
    margin: float | None
    reason: str


class DecisionEngine:
    """Evaluates top-K retrieved candidates and decides whether to serve or abstain."""

    def __init__(self, config: DecisionConfig | None = None) -> None:
        self.config = config or DecisionConfig()

    def evaluate(
        self,
        query: str,
        candidates: list[SearchCandidate],
    ) -> DecisionResult:
        """Apply threshold, top-two ambiguity margin, and polarity guards."""
        if not candidates:
            return DecisionResult(
                decision="miss",
                cache_hit=False,
                matched_faq_id=None,
                approved_answer=None,
                similarity=0.0,
                margin=None,
                reason="no_candidates",
            )

        top1 = candidates[0]
        margin: float | None = (
            float(top1.similarity - candidates[1].similarity)
            if len(candidates) >= 2
            else None
        )

        if top1.similarity < self.config.similarity_threshold:
            return DecisionResult(
                decision="miss",
                cache_hit=False,
                matched_faq_id=None,
                approved_answer=None,
                similarity=top1.similarity,
                margin=margin,
                reason="below_threshold",
            )

        if (
            self.config.min_margin is not None
            and margin is not None
            and margin < self.config.min_margin
        ):
            return DecisionResult(
                decision="miss",
                cache_hit=False,
                matched_faq_id=None,
                approved_answer=None,
                similarity=top1.similarity,
                margin=margin,
                reason="ambiguous_margin",
            )

        if self.config.enable_polarity_guard:
            is_mismatch, _ = check_polarity_mismatch(query, top1.canonical_question)
            if is_mismatch:
                return DecisionResult(
                    decision="miss",
                    cache_hit=False,
                    matched_faq_id=None,
                    approved_answer=None,
                    similarity=top1.similarity,
                    margin=margin,
                    reason="polarity_mismatch",
                )

        return DecisionResult(
            decision="hit",
            cache_hit=True,
            matched_faq_id=top1.faq_id,
            approved_answer=top1.approved_answer,
            similarity=top1.similarity,
            margin=margin,
            reason="accepted",
        )

