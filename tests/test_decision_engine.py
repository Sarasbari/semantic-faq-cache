"""Unit tests for the M4 Decision Engine."""

import pytest

from semantic_cache.decision_engine import DecisionConfig, DecisionEngine
from semantic_cache.vector_store import SearchCandidate


def _candidate(faq_id: str, sim: float, question: str = "When will I receive my refund?") -> SearchCandidate:
    return SearchCandidate(
        faq_id=faq_id,
        canonical_question=question,
        approved_answer=f"Answer for {faq_id}",
        category="Refund Processing",
        version="1.0",
        similarity=sim,
        index_position=0,
    )


def test_decision_config_validation() -> None:
    with pytest.raises(ValueError):
        DecisionConfig(similarity_threshold=1.5)
    with pytest.raises(ValueError):
        DecisionConfig(similarity_threshold=-0.1)
    with pytest.raises(ValueError):
        DecisionConfig(similarity_threshold=0.8, min_margin=-0.05)


def test_accepts_high_confidence_non_conflicting_match() -> None:
    engine = DecisionEngine(DecisionConfig(similarity_threshold=0.80, min_margin=0.05))
    candidates = [_candidate("FAQ_REFUND_TIMELINE", 0.89), _candidate("FAQ_REFUND_STATUS", 0.72)]
    res = engine.evaluate("How long does a refund take?", candidates)

    assert res.decision == "hit"
    assert res.cache_hit is True
    assert res.matched_faq_id == "FAQ_REFUND_TIMELINE"
    assert res.approved_answer == "Answer for FAQ_REFUND_TIMELINE"
    assert res.reason == "accepted"
    assert pytest.approx(res.margin, abs=1e-6) == 0.17


def test_abstains_when_no_candidates() -> None:
    engine = DecisionEngine()
    res = engine.evaluate("Any question?", [])
    assert res.decision == "miss"
    assert res.cache_hit is False
    assert res.reason == "no_candidates"


def test_abstains_below_similarity_threshold() -> None:
    engine = DecisionEngine(DecisionConfig(similarity_threshold=0.85))
    candidates = [_candidate("FAQ_REFUND_TIMELINE", 0.84), _candidate("FAQ_REFUND_STATUS", 0.60)]
    res = engine.evaluate("How long does a refund take?", candidates)

    assert res.decision == "miss"
    assert res.cache_hit is False
    assert res.matched_faq_id is None
    assert res.reason == "below_threshold"


def test_abstains_on_ambiguous_top_two_margin() -> None:
    engine = DecisionEngine(DecisionConfig(similarity_threshold=0.75, min_margin=0.05))
    candidates = [_candidate("FAQ_REFUND_TIMELINE", 0.81), _candidate("FAQ_REFUND_STATUS", 0.79)]
    res = engine.evaluate("Refund?", candidates)

    assert res.decision == "miss"
    assert res.cache_hit is False
    assert res.reason == "ambiguous_margin"


def test_abstains_on_polarity_mismatch_and_can_be_toggled() -> None:
    candidates = [
        _candidate(
            "FAQ_REFUND_TIMELINE",
            0.90,
            question="When will I receive my refund after returning an item?",
        ),
        _candidate("FAQ_REFUND_STATUS", 0.65),
    ]
    query = "I do not want a refund, keep the item."

    strict_engine = DecisionEngine(DecisionConfig(similarity_threshold=0.80, enable_polarity_guard=True))
    res_strict = strict_engine.evaluate(query, candidates)
    assert res_strict.decision == "miss"
    assert res_strict.reason == "polarity_mismatch"

    relaxed_engine = DecisionEngine(DecisionConfig(similarity_threshold=0.80, enable_polarity_guard=False))
    res_relaxed = relaxed_engine.evaluate(query, candidates)
    assert res_relaxed.decision == "hit"
    assert res_relaxed.matched_faq_id == "FAQ_REFUND_TIMELINE"

