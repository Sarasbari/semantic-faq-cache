"""End-to-end benchmarking comparing Direct Groq LLM vs. Semantic FAQ Cache."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from semantic_cache.api import build_decision_config_from_env, build_llm_provider_from_env
from semantic_cache.cache_manager import SemanticCacheManager
from semantic_cache.evaluator import load_eval_dataset


def _latency_summary(latencies_ms: list[float]) -> dict[str, float]:
    arr = np.array(latencies_ms, dtype=np.float64)
    return {
        "count": len(latencies_ms),
        "mean_ms": round(float(np.mean(arr)), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
    }


def run_benchmark(
    sample_hits: int = 8,
    sample_misses: int = 8,
    output_path: str | Path = "reports/benchmark_results.json",
) -> dict:
    """Benchmark Direct LLM vs. Semantic Cache on a balanced holdout workload."""
    load_dotenv()
    llm_provider = build_llm_provider_from_env()
    decision_config = build_decision_config_from_env()
    manager = SemanticCacheManager(
        faqs_path="data/faqs.json",
        decision_config=decision_config,
        llm_provider=llm_provider,
    )

    # Warm up embedding model & FAISS index
    _ = manager.embedding_engine.embed_text("warmup query")

    test_rows = load_eval_dataset("data/eval_test.jsonl")
    # Pick queries that are expected hits (English/Hindi where model has signal) and expected misses
    pos_rows = [r for r in test_rows if r["expected_decision"] == "hit" and r["language"] == "english"][:sample_hits]
    neg_rows = [r for r in test_rows if r["expected_decision"] == "miss"][:sample_misses]
    workload = pos_rows + neg_rows

    # 1. Semantic Cache pipeline
    cache_all_latencies: list[float] = []
    cache_hit_latencies: list[float] = []
    cache_miss_latencies: list[float] = []
    cache_tokens = 0
    accepted_hits = 0
    correct_hits = 0
    cache_llm_calls = 0

    for row in workload:
        resp = manager.query(row["question"])
        cache_all_latencies.append(resp.total_ms)
        cache_tokens += resp.total_tokens
        if resp.cache_hit:
            accepted_hits += 1
            cache_hit_latencies.append(resp.total_ms)
            if row["expected_decision"] == "hit" and resp.matched_faq_id == row["expected_faq_id"]:
                correct_hits += 1
        else:
            cache_miss_latencies.append(resp.total_ms)
            if resp.source == "llm_fallback":
                cache_llm_calls += 1

    # 2. Direct LLM baseline (every query hits the LLM)
    direct_latencies: list[float] = []
    direct_tokens = 0
    direct_errors = 0
    for row in workload:
        t0 = time.perf_counter()
        try:
            llm_resp = llm_provider.generate(row["question"])
            direct_tokens += llm_resp.total_tokens
            direct_latencies.append((time.perf_counter() - t0) * 1000.0)
        except Exception:
            direct_errors += 1

    total_reqs = len(workload)
    results = {
        "workload_size": total_reqs,
        "llm_provider": type(llm_provider).__name__,
        "llm_model": getattr(llm_provider, "model_name", "unknown"),
        "decision_config": {
            "similarity_threshold": decision_config.similarity_threshold,
            "min_margin": decision_config.min_margin,
            "enable_polarity_guard": decision_config.enable_polarity_guard,
        },
        "direct_llm": {
            **(_latency_summary(direct_latencies) if direct_latencies else {"count": 0}),
            "total_tokens": direct_tokens,
            "errors": direct_errors,
        },
        "semantic_cache_overall": {
            **_latency_summary(cache_all_latencies),
            "total_tokens": cache_tokens,
            "accepted_hits": accepted_hits,
            "correct_hits": correct_hits,
            "llm_calls_made": cache_llm_calls,
            "llm_call_reduction_pct": round((accepted_hits / total_reqs) * 100.0, 2),
            "correct_cache_reuse_pct": round((correct_hits / total_reqs) * 100.0, 2),
        },
        "semantic_cache_hit_only": _latency_summary(cache_hit_latencies) if cache_hit_latencies else {"count": 0},
        "semantic_cache_miss_only": _latency_summary(cache_miss_latencies) if cache_miss_latencies else {"count": 0},
    }

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    summary = run_benchmark()
    print(json.dumps(summary, indent=2))

