"""Retrieval-aware confusion matrix and latency metrics for M5."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class EvaluationRecord:
    """Single evaluated query outcome against ground-truth labels."""

    query_id: str
    question: str
    language: str
    eval_type: str
    expected_decision: Literal["hit", "miss"]
    expected_faq_id: str | None
    predicted_decision: Literal["hit", "miss"]
    matched_faq_id: str | None
    similarity: float
    margin: float | None
    reason: str
    latency_ms: float


@dataclass(frozen=True)
class EvaluationMetrics:
    """Aggregated evaluation metrics for a set of queries."""

    total: int
    tp: int
    wrong_faq_hits: int
    unknown_false_hits: int
    fp: int
    fn: int
    tn: int
    precision: float
    recall: float
    false_hit_rate: float
    p50_latency_ms: float
    p95_latency_ms: float


def compute_metrics(records: list[EvaluationRecord]) -> EvaluationMetrics:
    """Compute retrieval-aware TP, FP (wrong FAQ + unknown), FN, TN, and latencies."""
    if not records:
        raise ValueError("Cannot compute metrics on an empty record list.")

    tp = 0
    wrong_faq_hits = 0
    unknown_false_hits = 0
    fn = 0
    tn = 0

    for rec in records:
        if rec.expected_decision == "hit":
            if rec.predicted_decision == "hit":
                if rec.matched_faq_id == rec.expected_faq_id:
                    tp += 1
                else:
                    wrong_faq_hits += 1
            else:
                fn += 1
        else:
            if rec.predicted_decision == "hit":
                unknown_false_hits += 1
            else:
                tn += 1

    fp = wrong_faq_hits + unknown_false_hits
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    false_hit_rate = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    latencies = np.array([r.latency_ms for r in records], dtype=np.float64)
    p50 = float(np.percentile(latencies, 50))
    p95 = float(np.percentile(latencies, 95))

    return EvaluationMetrics(
        total=len(records),
        tp=tp,
        wrong_faq_hits=wrong_faq_hits,
        unknown_false_hits=unknown_false_hits,
        fp=fp,
        fn=fn,
        tn=tn,
        precision=precision,
        recall=recall,
        false_hit_rate=false_hit_rate,
        p50_latency_ms=p50,
        p95_latency_ms=p95,
    )

