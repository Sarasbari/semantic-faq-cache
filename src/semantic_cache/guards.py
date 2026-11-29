"""Conservative polarity and negation guards for M4.

Limitations:
    A keyword-based guard is not a full natural-language inference (NLI) negation
    detector. It cannot resolve scope or double-negation nuances (e.g., "Order
    hasn't shipped yet, can I cancel?" uses negation affirmatively to describe
    a pre-dispatch state). Its impact on precision and recall must be measured
    empirically in M5.
"""

from __future__ import annotations

from collections.abc import Iterable

_PUNCTUATION_TO_STRIP = ".,!?;:\"'()[]{}।|"

DEFAULT_NEGATION_TOKENS: frozenset[str] = frozenset(
    {
        # English
        "not",
        "no",
        "never",
        "cannot",
        "don't",
        "dont",
        "didn't",
        "didnt",
        "won't",
        "wont",
        "can't",
        "cant",
        "isn't",
        "isnt",
        "aren't",
        "arent",
        "haven't",
        "havent",
        "hasn't",
        "hasnt",
        # Hinglish (Romanized Hindi)
        "nahi",
        "nahin",
        "nhi",
        "mat",
        # Hindi (Devanagari)
        "नहीं",
        "न",
        "मत",
    }
)


def _tokenize_words(text: str) -> list[str]:
    """Split text on whitespace and strip boundary punctuation.

    We avoid regex \\w+ because Python's \\w splits Devanagari combining vowel
    signs (e.g., 'नहीं' would break at 'ी') and splits English contractions.
    """
    tokens: list[str] = []
    for raw in text.lower().split():
        cleaned = raw.strip(_PUNCTUATION_TO_STRIP)
        if cleaned:
            tokens.append(cleaned)
    return tokens


def find_negation_tokens(
    text: str,
    negation_tokens: Iterable[str] = DEFAULT_NEGATION_TOKENS,
) -> list[str]:
    """Return negation tokens found at word boundaries in text."""
    neg_set = frozenset(t.lower() for t in negation_tokens)
    return [tok for tok in _tokenize_words(text) if tok in neg_set]


def check_polarity_mismatch(
    query: str,
    canonical_question: str,
    negation_tokens: Iterable[str] = DEFAULT_NEGATION_TOKENS,
) -> tuple[bool, str | None]:
    """Detect whether query and canonical_question differ in negation polarity.

    Returns (is_mismatch, reason_detail).
    """
    query_negs = find_negation_tokens(query, negation_tokens=negation_tokens)
    faq_negs = find_negation_tokens(canonical_question, negation_tokens=negation_tokens)

    if bool(query_negs) != bool(faq_negs):
        return (
            True,
            f"polarity_mismatch(query_neg={query_negs}, faq_neg={faq_negs})",
        )
    return False, None

