"""Reproducible evaluation engine for threshold sweeps and holdout validation."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from semantic_cache.decision_engine import DecisionConfig, DecisionEngine
from semantic_cache.embeddings import EmbeddingEngine
from semantic_cache.metrics import EvaluationMetrics, EvaluationRecord, compute_metrics
from semantic_cache.vector_store import FaissVectorStore


def load_faqs(faqs_path: str | Path) -> list[dict]:
    """Load canonical FAQs from JSON."""
    with open(faqs_path, encoding="utf-8") as f:
        return json.load(f)


def load_eval_dataset(dataset_path: str | Path) -> list[dict]:
    """Load evaluation queries from a JSONL file."""
    with open(dataset_path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class Evaluator:
    """Runs end-to-end semantic cache retrieval + decision evaluation."""

    def __init__(
        self,
        faqs_path: str | Path = "data/faqs.json",
        embedding_engine: EmbeddingEngine | None = None,
    ) -> None:
        self.faqs = load_faqs(faqs_path)
        self.embedding_engine = embedding_engine or EmbeddingEngine()
        self.vector_store = FaissVectorStore(
            dimension=self.embedding_engine.dimension,
            model_name=self.embedding_engine.model_name,
        )
        faq_vectors = self.embedding_engine.embed_batch(
            [faq["canonical_question"] for faq in self.faqs]
        )
        self.vector_store.add_items(faq_vectors, self.faqs)
        # Warm up model & FAISS path before measuring latency
        _ = self.vector_store.search(self.embedding_engine.embed_text("warmup query"), top_k=2)

    def evaluate_dataset(
        self,
        dataset_path: str | Path,
        config: DecisionConfig,
        top_k: int = 2,
    ) -> tuple[EvaluationMetrics, list[EvaluationRecord]]:
        """Evaluate all queries in a JSONL dataset under a given DecisionConfig."""
        rows = load_eval_dataset(dataset_path)
        decision_engine = DecisionEngine(config)
        records: list[EvaluationRecord] = []

        for row in rows:
            t0 = time.perf_counter()
            q_vec = self.embedding_engine.embed_text(row["question"])
            candidates = self.vector_store.search(q_vec, top_k=top_k)
            result = decision_engine.evaluate(row["question"], candidates)
            latency_ms = (time.perf_counter() - t0) * 1000.0

            records.append(
                EvaluationRecord(
                    query_id=row["id"],
                    question=row["question"],
                    language=row["language"],
                    eval_type=row["eval_type"],
                    expected_decision=row["expected_decision"],
                    expected_faq_id=row["expected_faq_id"],
                    predicted_decision=result.decision,
                    matched_faq_id=result.matched_faq_id,
                    similarity=result.similarity,
                    margin=result.margin,
                    reason=result.reason,
                    latency_ms=latency_ms,
                )
            )

        return compute_metrics(records), records

    def run_threshold_sweep(
        self,
        dataset_path: str | Path,
        configs: list[tuple[str, DecisionConfig]],
        output_csv: str | Path | None = "reports/threshold_sweep.csv",
    ) -> pd.DataFrame:
        """Evaluate a list of named DecisionConfigs and optionally save CSV report."""
        summary_rows: list[dict] = []
        for experiment_name, cfg in configs:
            metrics, _ = self.evaluate_dataset(dataset_path, cfg)
            summary_rows.append(
                {
                    "experiment": experiment_name,
                    "threshold": cfg.similarity_threshold,
                    "min_margin": cfg.min_margin if cfg.min_margin is not None else 0.0,
                    "polarity_guard": cfg.enable_polarity_guard,
                    "correct_hits": metrics.tp,
                    "wrong_faq_hits": metrics.wrong_faq_hits,
                    "unknown_false_hits": metrics.unknown_false_hits,
                    "misses": metrics.fn,
                    "correct_rejections": metrics.tn,
                    "precision": round(metrics.precision, 4),
                    "recall": round(metrics.recall, 4),
                    "false_hit_rate": round(metrics.false_hit_rate, 4),
                    "p50_latency_ms": round(metrics.p50_latency_ms, 2),
                    "p95_latency_ms": round(metrics.p95_latency_ms, 2),
                }
            )

        df = pd.DataFrame(summary_rows)
        if output_csv is not None:
            out_path = Path(output_csv)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(out_path, index=False)
        return df


def build_default_sweep_configs() -> list[tuple[str, DecisionConfig]]:
    """Create threshold sweep + margin and polarity guard ablation configs."""
    configs: list[tuple[str, DecisionConfig]] = []
    for t in [0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]:
        configs.append(
            (
                f"thresh_{t:.2f}_polarity_on",
                DecisionConfig(similarity_threshold=t, min_margin=None, enable_polarity_guard=True),
            )
        )
    # Ablation: polarity guard off at key thresholds
    for t in [0.75, 0.80, 0.85]:
        configs.append(
            (
                f"thresh_{t:.2f}_polarity_off",
                DecisionConfig(similarity_threshold=t, min_margin=None, enable_polarity_guard=False),
            )
        )
    # Ablation: top-two margin rule at key thresholds
    for t in [0.75, 0.80]:
        for m in [0.03, 0.05]:
            configs.append(
                (
                    f"thresh_{t:.2f}_margin_{m:.2f}",
                    DecisionConfig(similarity_threshold=t, min_margin=m, enable_polarity_guard=True),
                )
            )
    return configs


if __name__ == "__main__":
    evaluator = Evaluator()
    sweep_df = evaluator.run_threshold_sweep(
        "data/eval_dev.jsonl",
        build_default_sweep_configs(),
        output_csv="reports/threshold_sweep.csv",
    )
    print(sweep_df.to_string(index=False))

