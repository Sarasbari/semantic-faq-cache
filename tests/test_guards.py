"""Unit tests for M4 polarity and negation guards."""

from semantic_cache.guards import check_polarity_mismatch, find_negation_tokens


def test_find_negation_tokens_english_hinglish_hindi() -> None:
    assert find_negation_tokens("I do not want a refund.") == ["not"]
    assert find_negation_tokens("I don't want to cancel.") == ["don't"]
    assert find_negation_tokens("Refund nahi milega kya?") == ["nahi"]
    assert find_negation_tokens("Order cancel mat karo.") == ["mat"]
    assert find_negation_tokens("क्या मुझे रिफंड नहीं मिलेगा?") == ["नहीं"]


def test_find_negation_tokens_respects_word_boundaries() -> None:
    assert find_negation_tokens("Send me a notification when available.") == []
    assert find_negation_tokens("I noted the tracking number.") == []
    assert find_negation_tokens("Check my order status.") == []


def test_check_polarity_mismatch_detects_inversion() -> None:
    mismatch, detail = check_polarity_mismatch(
        query="I do not want a refund, I want to keep the item.",
        canonical_question="When will I receive my refund after returning an item?",
    )
    assert mismatch is True
    assert detail is not None and "not" in detail


def test_check_polarity_mismatch_allows_matching_polarity() -> None:
    mismatch_pos, _ = check_polarity_mismatch(
        query="How long does a refund take?",
        canonical_question="When will I receive my refund after returning an item?",
    )
    assert mismatch_pos is False

    mismatch_both_neg, _ = check_polarity_mismatch(
        query="Tracking update nahi ho rahi hai?",
        canonical_question="What should I do if my order tracking has not updated?",
    )
    assert mismatch_both_neg is False

