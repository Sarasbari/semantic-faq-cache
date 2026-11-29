"""Configurable LLM fallback providers with token and latency tracking for M6."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass

import httpx

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful, cautious e-commerce customer support assistant. "
    "Answer concisely. If the user's question is ambiguous or requires "
    "order-specific details or store policies you do not have, ask for "
    "clarification or advise contacting customer support rather than inventing "
    "policy numbers, timelines, or promises."
)


class LLMProviderError(RuntimeError):
    """Raised when an LLM provider fails, times out, or returns an invalid payload."""


@dataclass(frozen=True)
class LLMResponse:
    """Structured LLM fallback response with token and latency telemetry."""

    answer: str
    model_name: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float


class LLMProvider(ABC):
    """Abstract interface for fallback LLM providers."""

    @abstractmethod
    def generate(self, question: str) -> LLMResponse:
        """Generate a controlled fallback response for an uncached question."""


class MockLLMProvider(LLMProvider):
    """Deterministic offline provider for unit tests and local dry runs."""

    def __init__(
        self,
        model_name: str = "mock-llm-v1",
        simulated_latency_ms: float = 0.0,
        should_fail: bool = False,
    ) -> None:
        self.model_name = model_name
        self.simulated_latency_ms = simulated_latency_ms
        self.should_fail = should_fail
        self.call_count = 0

    def generate(self, question: str) -> LLMResponse:
        self.call_count += 1
        t0 = time.perf_counter()
        if self.simulated_latency_ms > 0:
            time.sleep(self.simulated_latency_ms / 1000.0)
        if self.should_fail:
            raise LLMProviderError("Simulated LLM provider failure.")

        answer = (
            "I don't have a verified FAQ policy for that specific query. "
            "Could you share more details or contact our support team for assistance?"
        )
        prompt_tokens = max(1, len(question.split()) + 20)
        completion_tokens = len(answer.split())
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return LLMResponse(
            answer=answer,
            model_name=self.model_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_ms=latency_ms,
        )


class OllamaProvider(LLMProvider):
    """Calls a local Ollama server via its /api/chat HTTP endpoint."""

    def __init__(
        self,
        base_url: str | None = None,
        model_name: str | None = None,
        timeout_seconds: float = 30.0,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> None:
        self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")
        self.model_name = model_name or os.getenv("OLLAMA_MODEL", "llama3.2")
        self.timeout_seconds = timeout_seconds
        self.system_prompt = system_prompt

    def generate(self, question: str) -> LLMResponse:
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model_name,
            "stream": False,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": question},
            ],
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise LLMProviderError(f"Ollama request failed: {exc}") from exc

        latency_ms = (time.perf_counter() - t0) * 1000.0
        answer = data.get("message", {}).get("content", "").strip()
        if not answer:
            raise LLMProviderError("Ollama returned an empty response.")

        prompt_tokens = int(data.get("prompt_eval_count", 0))
        completion_tokens = int(data.get("eval_count", 0))
        return LLMResponse(
            answer=answer,
            model_name=self.model_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_ms=latency_ms,
        )


class OpenAICompatibleProvider(LLMProvider):
    """Calls any OpenAI-compatible /v1/chat/completions endpoint."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model_name: str | None = None,
        timeout_seconds: float = 30.0,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> None:
        self.base_url = (base_url or os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key or os.getenv("LLM_API_KEY", "")
        self.model_name = model_name or os.getenv("LLM_MODEL", "gpt-4o-mini")
        self.timeout_seconds = timeout_seconds
        self.system_prompt = system_prompt

    def generate(self, question: str) -> LLMResponse:
        if not self.api_key:
            raise LLMProviderError("LLM_API_KEY is not configured.")

        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model_name,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": question},
            ],
        }
        t0 = time.perf_counter()
        try:
            resp = httpx.post(
                url,
                json=payload,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
                timeout=self.timeout_seconds,
            )
            resp.raise_for_status()
            data = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise LLMProviderError(f"OpenAI-compatible request failed: {exc}") from exc

        latency_ms = (time.perf_counter() - t0) * 1000.0
        choices = data.get("choices") or []
        answer = choices[0].get("message", {}).get("content", "").strip() if choices else ""
        if not answer:
            raise LLMProviderError("LLM endpoint returned an empty response.")

        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens", 0))
        completion_tokens = int(usage.get("completion_tokens", 0))
        total_tokens = int(usage.get("total_tokens", prompt_tokens + completion_tokens))
        return LLMResponse(
            answer=answer,
            model_name=self.model_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_ms=latency_ms,
        )

