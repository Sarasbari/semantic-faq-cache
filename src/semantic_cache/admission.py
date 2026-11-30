"""Cache-admission rules for Version 2 Dynamic Semantic Response Cache."""

from __future__ import annotations

from dataclasses import dataclass

from semantic_cache.logging_config import redact_pii


@dataclass(frozen=True)
class AdmissionConfig:
    """Safety rules controlling which LLM responses may enter the dynamic cache."""

    min_answer_chars: int = 15
    max_answer_chars: int = 2000
    reject_pii: bool = True


def should_admit_to_cache(
    question: str,
    answer: str,
    source: str,
    config: AdmissionConfig | None = None,
) -> tuple[bool, str]:
    """Decide whether a generated LLM response is safe to store in Tier 2.

    Returns (admit, reason).
    """
    cfg = config or AdmissionConfig()

    if source != "llm_fallback":
        return False, f"ineligible_source:{source}"

    cleaned_answer = answer.strip()
    if len(cleaned_answer) < cfg.min_answer_chars:
        return False, "answer_too_short"
    if len(cleaned_answer) > cfg.max_answer_chars:
        return False, "answer_too_long"

    if cfg.reject_pii:
        if redact_pii(question) != question:
            return False, "pii_detected_in_question"
        if redact_pii(cleaned_answer) != cleaned_answer:
            return False, "pii_detected_in_answer"

    return True, "admitted"

