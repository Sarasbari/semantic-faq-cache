# Semantic FAQ Cache for Customer Support

An intelligent, safety-gated semantic FAQ caching system that matches incoming customer support queries to pre-approved FAQs using sentence embeddings and FAISS, reducing unnecessary LLM calls while minimizing false hits.

> **Measured Result Statement:**  
> Cache hit precision: **84.62%**, recall: **22.45%**, threshold: **0.75** (`min_margin=0.03`, `polarity_guard=true`), false hits: **2** (1 wrong FAQ + 1 unknown false hit) on **100** held-out queries (`data/eval_test.jsonl`). LLM calls reduced by **12.5%** on the 16-query live Groq benchmark (`openai/gpt-oss-20b`). Median latency on cache hits was **5.18 ms** compared to **645.39 ms** for direct Groq LLM calls (measured after model warmup).

---

## 1. Project Overview

Version 1 implements a **Curated Approved Semantic FAQ Cache** for an e-commerce customer support domain:
- Preloads **30 canonical, human-approved FAQs** across 15 categories ([`data/faqs.json`](data/faqs.json)).
- Evaluates incoming queries against a **200-query labelled benchmark** split 50/50 into development ([`data/eval_dev.jsonl`](data/eval_dev.jsonl)) and holdout test ([`data/eval_test.jsonl`](data/eval_test.jsonl)) sets covering English, Hindi (Devanagari), and Hinglish.
- Routes accepted matches to the approved FAQ answer in **~5 ms** with **0 LLM tokens**, and routes uncertain/out-of-scope queries to a controlled LLM fallback without auto-inserting unverified answers into the FAQ index.

## 2. Problem Statement

Exact-string caches fail whenever customers rephrase a question (e.g., *"When will I receive my refund?"* vs. *"How long does a refund take?"*). Vector similarity solves paraphrasing, but introduces a dangerous failure mode: **high semantic similarity does not guarantee identical intent** (e.g., *"I do not want a refund"* vs. *"When will I receive my refund?"*).

The core engineering objective is to **maximize correct cache reuse while aggressively minimizing false hits**.

## 3. Architecture Diagram

![Semantic FAQ Cache — System Architecture (v1)](docs/images/system_architecture_v1.jpg)

<details>
<summary>View Mermaid Decision-Flow Diagram</summary>

```mermaid
flowchart TD
    A["Incoming Question (POST /query)"] --> B["Input Validation & Preprocessing"]
    B --> C["EmbeddingEngine (paraphrase-multilingual-MiniLM-L12-v2, 384-d)"]
    C --> D["L2 Normalization (||v||_2 = 1.0)"]
    D --> E["FAISS IndexFlatIP (Top-2 Retrieval)"]
    E --> F["DecisionEngine (Application Safety Layer)"]
    F --> G{"sim1 >= 0.75?"}
    G -- No --> M["CACHE MISS -> Controlled LLM Fallback"]
    G -- Yes --> H{"sim1 - sim2 >= 0.03?"}
    H -- No --> M
    H -- Yes --> I{"Polarity Match?"}
    I -- No --> M
    I -- Yes --> J["CACHE HIT -> Return Approved FAQ Answer"]
```

</details>

## 4. Request Lifecycle

1. **Validate & Preprocess**: Reject empty/blank queries; collapse redundant whitespace while preserving punctuation and negation tokens.
2. **Embed & Normalize**: Encode text into a 384-dimensional `float32` vector and $L_2$-normalize to unit length.
3. **Top-2 Vector Search**: Query `faiss.IndexFlatIP` to retrieve the top two FAQ candidates and map integer positions back to business `faq_id`s.
4. **Decision Gating**:
   - Check `top_1_similarity >= similarity_threshold` (`0.75`).
   - Check `top_1_similarity - top_2_similarity >= min_margin` (`0.03`) to reject ambiguous matches.
   - Check `check_polarity_mismatch()` to reject inverted-negation queries.
5. **Serve or Fallback**:
   - **Cache Hit**: Return approved answer (`llm_ms=0`, `total_tokens=0`).
   - **Cache Miss**: Invoke configured LLM fallback (`OpenAICompatibleProvider` / Groq or `OllamaProvider`), or degrade safely to `SAFE_FALLBACK_MESSAGE` if the provider fails.
6. **Structured Logging**: Emit JSONL telemetry to `logs/requests.jsonl` with emails, phone numbers, and order IDs redacted.

## 5. Technology Choices

| Component | Choice | Rationale |
|---|---|---|
| Language & Math | Python 3.12 + NumPy | Explicit vector math and normalization |
| Embeddings | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | Lightweight 384-d multilingual bi-encoder |
| Vector Store | `faiss-cpu` (`IndexFlatIP`) | Exact inner-product search with zero-config setup |
| API & Validation | FastAPI + Pydantic | Strict input/output schemas, OpenAPI docs, `lifespan` warmup |
| Evaluation | `pandas` + `pytest` | Reproducible threshold sweeps and 40 unit/API tests |
| Live LLM Fallback | Groq (`openai/gpt-oss-20b`) via `httpx` | Fast OpenAI-compatible inference with graceful error fallback |

## 6. Embedding Model Explanation

`paraphrase-multilingual-MiniLM-L12-v2` tokenizes text using a SentencePiece multilingual vocabulary, passes token IDs through 12 Transformer layers, and mean-pools token embeddings into a fixed **384-dimensional** vector.

- **Formal scripts perform well**: English (`mean sim = 0.733`) and Devanagari Hindi (`mean sim = 0.764`) align closely.
- **Romanized Hinglish limitation**: Subword fragmentation (e.g., splitting `"wapas"` into `['▁wa', 'pas']`) lowers Hinglish similarity (`mean sim = 0.453`), which we explicitly measure rather than hiding.

## 7. Similarity Calculation Explanation

For any two vectors $A$ and $B$, cosine similarity is:
$$\cos(\theta) = \frac{A \cdot B}{\|A\|_2 \|B\|_2}$$

Because `EmbeddingEngine` $L_2$-normalizes every vector ($\|A\|_2 = \|B\|_2 = 1.0$), cosine similarity simplifies directly to the inner product $A \cdot B$, which `faiss.IndexFlatIP` computes exactly in $\mathcal{O}(N \cdot d)$ time.

## 8. Decision-Engine Design

The vector store never makes safety decisions. [`DecisionEngine`](src/semantic_cache/decision_engine.py) applies three independent, configurable rules:
1. **Similarity Threshold (`0.75`)**: Filters out low-similarity queries.
2. **Top-Two Ambiguity Margin (`0.03`)**: Abstains when the top two FAQs are too close in score.
3. **Polarity/Negation Guard** ([`guards.py`](src/semantic_cache/guards.py)): Flags mismatches across English (`not`, `no`, `never`, `don't`, ...), Hinglish (`nahi`, `nahin`, `mat`), and Hindi (`नहीं`, `न`, `मत`) using Unicode-safe word boundary tokenization.

## 9. Evaluation Methodology

- **Retrieval-aware Confusion Matrix**: A predicted `hit` is a `TP` only if `matched_faq_id == expected_faq_id`. Wrong FAQ mappings and hits on negative/ambiguous queries both count as `FP`.
- **Zero-Leakage Split**: Thresholds and guard ablations are swept strictly on `data/eval_dev.jsonl` (`100` queries), frozen, and evaluated once on `data/eval_test.jsonl` (`100` queries).

## 10. Threshold Sweep Results (`data/eval_dev.jsonl`)

Full CSV available in [`reports/threshold_sweep.csv`](reports/threshold_sweep.csv). Key rows:

| Experiment | Threshold | Min Margin | Polarity Guard | Correct Hits | Wrong FAQ | Unknown False Hits | Precision | Recall | False Hit Rate |
|---|---:|---:|:---:|---:|---:|---:|---:|---:|---:|
| `thresh_0.75_polarity_off` | 0.75 | 0.00 | False | 13 | 1 | 3 | 0.7647 | 0.2653 | 0.0784 |
| `thresh_0.75_polarity_on` | 0.75 | 0.00 | True | 13 | 0 | 3 | 0.8125 | 0.2600 | 0.0600 |
| **`thresh_0.75_margin_0.03`** | **0.75** | **0.03** | **True** | **11** | **0** | **1** | **0.9167** | **0.2200** | **0.0200** |
| `thresh_0.80_margin_0.03` | 0.80 | 0.03 | True | 9 | 0 | 1 | 0.9000 | 0.1800 | 0.0200 |
| `thresh_0.90_polarity_on` | 0.90 | 0.00 | True | 5 | 0 | 0 | 1.0000 | 0.1000 | 0.0000 |

**Holdout Test Results (`data/eval_test.jsonl`, frozen config `0.75 / 0.03 / polarity=True`):**
- **Overall (`n=100`):** `TP=11`, `WrongFAQ=1`, `UnknownFalseHit=1`, `FN=38`, `TN=49` | **Precision: 84.62%** | **Recall: 22.45%** | **False Hit Rate: 3.92%** | `p50=4.96 ms`, `p95=5.87 ms`.
- **By Language:** English (`Prec=0.8000, Rec=0.3333`), Hindi (`Prec=1.0000, Rec=0.2222`), Hinglish (`Prec=1.0000, Rec=0.0625`).

## 11. Benchmark Results

### Version 1 — Approved FAQ Cache (`reports/benchmark_results.json`)

Measured on a 16-query holdout workload (`openai/gpt-oss-20b` on Groq, after warmup):

| Path | Count | Mean (ms) | p50 (ms) | p95 (ms) | Total Tokens |
|---|---:|---:|---:|---:|---:|
| Direct LLM (no cache) | 16 | 807.95 | 645.39 | 2100.15 | 5053 |
| Semantic Cache Hit only | 2 | 5.18 | 5.18 | 5.24 | 0 |
| Semantic Cache Miss only | 14 | 857.30 | 721.94 | 1748.67 | 4633 |
| Hybrid Cache Overall | 16 | 750.79 | 698.57 | 1740.29 | 4633 |

### Version 2 — Two-Tier Dynamic Redis Cache (`reports/benchmark_v2_results.json`)

Measured on a 16-query 2-pass workload (`openai/gpt-oss-20b` on Groq + live Redis Stack on `localhost:6379`, `0` errors across all 3 pipelines):

| Pipeline | Mean (ms) | p50 (ms) | p95 (ms) | Total Tokens | Cache Hits | LLM Calls Made | LLM Call Reduction |
|---|---:|---:|---:|---:|---:|---:|---:|
| Direct Groq LLM | 677.32 | 626.53 | 938.56 | 4595 | 0 | 16 | 0.0% |
| V1 (Tier 1 FAISS only) | 573.15 | 667.09 | 897.16 | 3939 | 3 | 13 | 18.75% |
| **V2 (Tier 1 FAISS + Tier 2 Redis)** | **431.45** | **598.72** | **754.13** | **3004** | **5** (`3` T1 + `2` T2) | **11** | **31.25%** |

- **Admission & PII Safety:** `7` safe out-of-catalog responses were admitted to Redis Tier 2 (`admitted_to_tier2 = 7`), and all `4` queries containing order IDs or emails were blocked (`pii_blocked_from_tier2 = 4`).
- **Token & Latency Savings:** V2 cut total tokens by **34.6%** vs. Direct Groq LLM (`3004` vs. `4595`) and reduced mean latency by **36.3%** (`431.45 ms` vs. `677.32 ms`).

## 12. Known Limitations

1. **Romanized Hinglish Recall**: `paraphrase-multilingual-MiniLM-L12-v2` fragments Romanized Hindi into small subwords, yielding `6.25%` holdout recall on Hinglish (while maintaining `100%` precision / `0` false hits).
2. **Keyword Negation Heuristic**: The polarity guard cannot parse complex scope (e.g., *"Order hasn't shipped yet"* vs *"before it has been shipped"*).
3. **Flat Index Scaling**: `IndexFlatIP` is $\mathcal{O}(N \cdot d)$; ideal up to ~10k FAQs, after which HNSW/IVF indexing is needed.

## 13. Installation Instructions

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # Add your LLM_API_KEY or Ollama settings
```

Run tests:
```bash
PYTHONPATH=src .venv/bin/pytest tests/ -v
```

Run threshold sweep:
```bash
PYTHONPATH=src .venv/bin/python -m semantic_cache.evaluator
```

## 14. API Usage

Start the FastAPI server:
```bash
PYTHONPATH=src .venv/bin/uvicorn semantic_cache.api:app --reload
```

Health check:
```bash
curl http://127.0.0.1:8000/health
```

Query endpoint:
```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "When will I get my refund after returning a product?"}'
```

## 15. Future Improvements

- **M9 Production Extension**: Redis + RedisVL `SemanticCache` with distributed TTL and tenant-isolated namespaces.
- **Hinglish Retrieval**: Add canonical Hinglish variants per FAQ or fine-tune/evaluate Hinglish-capable multilingual embeddings.
- **Version 2 Dynamic Cache**: Cache approved LLM fallback responses with strict admission rules and TTL.

### Planned Version 2 Architecture (Future Implementation)

![Semantic FAQ Cache — Full System Architecture (V1 Implemented + V2 Roadmap)](docs/images/system_architecture_v2_roadmap.jpg)
