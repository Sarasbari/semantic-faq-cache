"""Live 3-way benchmark: Direct Groq LLM vs. V1 (Tier 1) vs. V2 (Tier 1 + Tier 2 Redis)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from semantic_cache.api import build_decision_config_from_env, build_llm_provider_from_env
from semantic_cache.cache_manager import SemanticCacheManager
from semantic_cache.decision_engine import DecisionConfig
from semantic_cache.dynamic_cache import DynamicCacheManager
from semantic_cache.embeddings import EmbeddingEngine
from semantic_cache.redis_store import RedisVectorStore


def _latency_stats(latencies_ms: list[float]) -> dict[str, float]:
    arr = np.array(latencies_ms, dtype=np.float64)
    return {
        "count": len(latencies_ms),
        "mean_ms": round(float(np.mean(arr)), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
    }


def build_two_pass_workload() -> list[str]:
    """16-query stream: 8 Pass-1 queries followed by 8 paraphrased Pass-2 queries."""
    pass1 = [
        # 2 Tier-1 FAQ queries
        "When will I get my refund after returning a product?",
        "How many days does standard delivery take?",
        # 4 Out-of-scope queries (eligible for Tier 2 admission)
        "Do you offer gift wrapping and personalized gift messages?",
        "How can I download a GST invoice for my business purchase?",
        "Do you ship internationally to the United States?",
        "Do you support No-Cost EMI on credit cards?",
        # 2 PII queries (must be blocked by Tier 2 admission rules)
        "Where is my package for order ORD-102938?",
        "Please update my email alex.kumar@example.com on my order.",
    ]
    pass2 = [
        # 2 Tier-1 paraphrases
        "After I return an item, when will my refund arrive?",
        "What is the normal timeline for standard shipping?",
        # 4 Out-of-scope paraphrases (should hit Tier 2 Dynamic Cache!)
        "Do you provide gift wrapping and custom gift notes?",
        "How do I get a GST tax invoice for a business order?",
        "Do you offer international delivery to the US?",
        "Is No-Cost EMI available for credit card payments?",
        # 2 PII paraphrases (must NOT hit Tier 2)
        "What is the status of my order ORD-556677?",
        "Can you change email priya.sharma@example.com for my order?",
    ]
    return pass1 + pass2


def run_v2_benchmark(output_path: str | Path = "reports/benchmark_v2_results.json") -> dict:
    load_dotenv()
    workload = build_two_pass_workload()
    eng = EmbeddingEngine()
    llm = build_llm_provider_from_env()
    t1_cfg = build_decision_config_from_env()

    # Warm up embedding model
    _ = eng.embed_text("warmup")

    # 1. Direct Groq LLM (paced to respect Groq 30 RPM free-tier limit)
    direct_latencies: list[float] = []
    direct_tokens = 0
    direct_errors = 0
    for q in workload:
        time.sleep(2.2)
        t0 = time.perf_counter()
        try:
            resp = llm.generate(q)
            direct_tokens += resp.total_tokens
            direct_latencies.append((time.perf_counter() - t0) * 1000.0)
        except Exception:
            direct_errors += 1

    # 2. V1 SemanticCacheManager (Tier 1 only)
    v1_mgr = SemanticCacheManager(
        faqs_path="data/faqs.json",
        embedding_engine=eng,
        decision_config=t1_cfg,
        llm_provider=llm,
    )
    v1_latencies: list[float] = []
    v1_tokens = 0
    v1_hits = 0
    v1_llm_calls = 0
    v1_errors = 0
    for q in workload:
        r = v1_mgr.query(q)
        v1_latencies.append(r.total_ms)
        v1_tokens += r.total_tokens
        if r.cache_hit:
            v1_hits += 1
        elif r.source == "llm_fallback":
            v1_llm_calls += 1
            time.sleep(2.2)
        else:
            v1_errors += 1
            time.sleep(2.2)

    # 3. V2 DynamicCacheManager (Tier 1 FAISS + Tier 2 Redis Stack)
    tier2_store = RedisVectorStore(
        dimension=eng.dimension,
        model_name=eng.model_name,
        redis_url="redis://localhost:6379",
        index_name="bench_v2_dyn_idx",
        prefix="bench_v2_dyn",
        ttl_seconds=3600,
    )
    try:
        v2_mgr = DynamicCacheManager(
            faqs_path="data/faqs.json",
            embedding_engine=eng,
            tier1_config=t1_cfg,
            tier2_config=DecisionConfig(similarity_threshold=0.80, min_margin=None),
            tier2_store=tier2_store,
            llm_provider=llm,
        )
        v2_latencies: list[float] = []
        v2_tokens = 0
        v2_tier1_hits = 0
        v2_tier2_hits = 0
        v2_llm_calls = 0
        v2_errors = 0
        v2_admitted = 0
        v2_pii_blocked = 0

        for q in workload:
            r = v2_mgr.query(q)
            v2_latencies.append(r.total_ms)
            v2_tokens += r.total_tokens
            if r.source == "semantic_cache":
                v2_tier1_hits += 1
            elif r.source == "dynamic_cache":
                v2_tier2_hits += 1
            elif r.source == "llm_fallback":
                v2_llm_calls += 1
                if r.admitted_to_dynamic_cache:
                    v2_admitted += 1
                elif "pii_detected" in r.admission_reason:
                    v2_pii_blocked += 1
                time.sleep(2.2)
            else:
                v2_errors += 1
                time.sleep(2.2)
    finally:
        tier2_store.index.delete(drop=True)

    total = len(workload)
    v2_total_hits = v2_tier1_hits + v2_tier2_hits
    results = {
        "workload_size": total,
        "llm_model": getattr(llm, "model_name", "unknown"),
        "direct_llm": {
            **(_latency_stats(direct_latencies) if direct_latencies else {"count": 0}),
            "total_tokens": direct_tokens,
            "errors": direct_errors,
        },
        "v1_approved_faq_only": {
            **_latency_stats(v1_latencies),
            "total_tokens": v1_tokens,
            "cache_hits": v1_hits,
            "llm_calls_made": v1_llm_calls,
            "fallback_errors": v1_errors,
            "llm_call_reduction_pct": round((v1_hits / total) * 100.0, 2),
        },
        "v2_two_tier_dynamic_redis": {
            **_latency_stats(v2_latencies),
            "total_tokens": v2_tokens,
            "tier1_hits": v2_tier1_hits,
            "tier2_dynamic_hits": v2_tier2_hits,
            "total_cache_hits": v2_total_hits,
            "llm_calls_made": v2_llm_calls,
            "fallback_errors": v2_errors,
            "admitted_to_tier2": v2_admitted,
            "pii_blocked_from_tier2": v2_pii_blocked,
            "llm_call_reduction_pct": round((v2_total_hits / total) * 100.0, 2),
        },
    }
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    print(json.dumps(run_v2_benchmark(), indent=2))

