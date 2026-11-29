"""Structured JSONL request logging with PII redaction for M7."""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path

from semantic_cache.cache_manager import CacheResponse

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[-\s]?)?\d{10}(?!\d)")
_ORDER_ID_RE = re.compile(r"\b(?:ORD|ORDER)[-_#]?\d{4,}\b", re.IGNORECASE)


def redact_pii(text: str) -> str:
    """Redact emails, 10-digit phone numbers, and order IDs before logging."""
    masked = _EMAIL_RE.sub("[EMAIL]", text)
    masked = _PHONE_RE.sub("[PHONE]", masked)
    masked = _ORDER_ID_RE.sub("[ORDER_ID]", masked)
    return masked


class StructuredLogger:
    """Writes redacted request telemetry as JSON Lines (JSONL)."""

    def __init__(self, log_path: str | Path = "logs/requests.jsonl") -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._logger = logging.getLogger("semantic_cache.api")
        if not self._logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter("%(message)s"))
            self._logger.addHandler(handler)
            self._logger.setLevel(logging.INFO)

    def log_query(self, question: str, response: CacheResponse) -> dict:
        """Persist and emit a single redacted JSONL telemetry record."""
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "question_redacted": redact_pii(question),
            "decision": response.decision,
            "cache_hit": response.cache_hit,
            "matched_faq_id": response.matched_faq_id,
            "similarity": round(response.similarity, 4),
            "margin": round(response.margin, 4) if response.margin is not None else None,
            "reason": response.reason,
            "source": response.source,
            "embedding_ms": round(response.embedding_ms, 3),
            "search_ms": round(response.search_ms, 3),
            "decision_ms": round(response.decision_ms, 3),
            "llm_ms": round(response.llm_ms, 3),
            "total_ms": round(response.total_ms, 3),
            "total_tokens": response.total_tokens,
        }
        line = json.dumps(record, ensure_ascii=False)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        self._logger.info(line)
        return record

