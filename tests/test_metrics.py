"""Unit tests for M5 retrieval-aware evaluation metrics."""

import pytest

from semantic_cache.metrics import EvaluationRecord, compute_metrics


def _rec(
    expected_decision: str,
    expected_faq_id: str | None,
    predicted_decision: str,
    matched_faq_id: str | None,
    latency_ms: float = 10.0,
) -> EvaluationRecord:
    return EvaluationRecord(
        query_id="Q1",
        question="test",
        language="english",
        eval_type="test",
        expected_decision=expected_decision,  # type: ignore[arg-type]
        expected_faq_id=expected_faq_id,
        predicted_decision=predicted_decision,  # type: ignore[arg-type]
        matched_faq_id=matched_faq_id,
        similarity=0.8,
        margin=0.1,
        reason="test",
        latency_ms=latency_ms,
    )


def test_compute_metrics_tracks_wrong_faq_and_unknown_false_hits() -> None:
    records = [
        _rec("hit", "FAQ_A", "hit", "FAQ_A", latency_ms=10.0),   # TP
        _rec("hit", "FAQ_A", "hit", "FAQ_A", latency_ms=20.0),   # TP
        _rec("hit", "FAQ_A", "hit", "FAQ_B", latency_ms=30.0),   # wrong_faq_hit (FP)
        _rec("hit", "FAQ_A", "miss", None, latency_ms=40.0),     # FN
        _rec("miss", None, "hit", "FAQ_A", latency_ms=50.0),     # unknown_false_hit (FP)
        _rec("miss", None, "miss", None, latency_ms=60.0),       # TN
    ]
    m = compute_metrics(records)

    assert m.total == 6
    assert m.tp == 2
    assert m.wrong_faq_hits == 1
    assert m.unknown_false_hits == 1
    assert m.fp == 2
    assert m.fn == 1
    assert m.tn == 1
    assert m.precision == pytest.approx(2 / 4)
    assert m.recall == pytest.approx(2 / 3)
    assert m.false_hit_rate == pytest.approx(2 / 3)
    assert m.p50_latency_ms == pytest.approx(35.0)
    assert m.p95_latency_ms == pytest.approx(57.5)


def test_compute_metrics_zero_division_safety() -> None:
    records = [_rec("miss", None, "miss", None, latency_ms=5.0)]
    m = compute_metrics(records)
    assert m.precision == 0.0
    assert m.recall == 0.0
    assert m.false_hit_rate == 0.0


def test_compute_metrics_rejects_empty() -> None:
    with pytest.raises(ValueError):
        compute_metrics([])

