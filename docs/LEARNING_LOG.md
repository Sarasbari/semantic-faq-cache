# Milestone 1: Embedding Engine

## Concepts learned
- **Embeddings:** Dense 384-dimensional `float32` vectors produced by passing subword tokens through `paraphrase-multilingual-MiniLM-L12-v2` and mean-pooling token representations.
- **Vector dimensionality:** Fixed at 384 regardless of input sentence length (`(384,)` for single query, `(N, 384)` for batch).
- **L2 Normalization:** Dividing a vector by its Euclidean norm ($\|v\|_2$) scales it to unit length ($1.0$), removing magnitude differences so dot product equals cosine similarity.

## Implementation decisions
- **Why Sentence Transformers:** Provides a clean PyTorch/HuggingFace wrapper for pretrained bi-encoder sentence models with mean pooling.
- **Why `paraphrase-multilingual-MiniLM-L12-v2`:** Supports 50+ languages (including English and Devanagari Hindi) in a lightweight 384-d architecture suitable for CPU inference.
- **Why explicit NumPy normalization:** Implemented `normalize_vector()` in NumPy rather than relying only on `normalize_embeddings=True` to keep the math transparent, guard against zero-norm vectors, and verify equivalence in tests.

## Important functions (`src/semantic_cache/embeddings.py`)
- `preprocess_text(text)` — validates non-empty `str`, collapses whitespace, preserves casing/punctuation/negation words.
- `normalize_vector(vector)` — L2-normalizes 1D or 2D NumPy arrays and rejects zero-norm vectors.
- `EmbeddingEngine.embed_text(text)` / `embed_batch(texts)` — encodes and normalizes queries.
- `EmbeddingEngine.tokenize_debug(text)` — inspects SentencePiece subword tokenization.

## Experiments (Observed Results vs. `"When will I receive my refund after returning an item?"`)
- **English paraphrase** (`"How many days does it take for a refund to reach my bank account?"`): `sim = 0.7286`
- **Devanagari Hindi paraphrase** (`"वापसी के बाद रिफंड मिलने में कितने दिन लगते हैं?"`): `sim = 0.7127`
- **Hinglish paraphrase** (`"Refund kab tak aayega account mein?"`): `sim = 0.3352`
- **Hinglish colloquial paraphrase** (`"Mera paisa wapas kab milega?"`): `sim = 0.0172`
- **Negation hard negative** (`"I do not want a refund, I want to keep the item."`): `sim = 0.5270`
- **Unrelated query** (`"How do I permanently delete my account?"`): `sim = 0.1205`

## Problems encountered & key takeaways
- **Romanized Hinglish limitation:** The SentencePiece tokenizer fragments Romanized Hindi words (`'▁wa', 'pas'`, `'▁mi', 'lega'`, `'▁Re', 'fund'`) because the model was trained on formal scripts (English + Devanagari), not Romanized Hindi. Consequently, Hinglish paraphrases scored *lower* than an English negation sentence (`0.3352` and `0.0172` vs `0.5270`).
- **HF Xet download hang:** `huggingface_hub` stalled at 0 bytes until `HF_HUB_DISABLE_XET=1` was set.

## What I can explain independently
- How text becomes a 384-d unit vector and why `dot(A, B) == cosine_similarity(A, B)` after L2 normalization.
- Why multilingual models handle Devanagari Hindi well (`0.7127`) while struggling on Romanized Hinglish (`0.0172`–`0.3352`).

## Remaining doubts
- How we will handle Hinglish queries in later milestones (e.g., testing alternative multilingual models or adding Hinglish canonical variants / transliteration if needed).


---

# Milestone 2: Similarity Engine

## Concepts learned
- **General Cosine Similarity vs. Dot Product:** $\cos(\theta) = \frac{a \cdot b}{\|a\|_2 \|b\|_2}$ reduces to `np.dot(a, b)` when both vectors are $L_2$-normalized.
- **Vectorized Ranking (`corpus @ query`):** Matrix-vector multiplication computes similarities against all 30 FAQs in a single BLAS call in $\mathcal{O}(N \cdot d)$ time.
- **Numerical Clipping:** `np.clip(scores, -1.0, 1.0)` prevents `float32` rounding errors like `1.0000001`.

## Important functions (`src/semantic_cache/similarity.py`)
- `cosine_similarity(vec_a, vec_b)` — explicit cosine formula with zero-norm & dimension checks.
- `dot_product_similarity(vec_a, vec_b)` — fast inner product for unit vectors.
- `rank_candidates(query_vec, corpus_vecs, top_k=2)` — returns top-K `(index, score)` pairs sorted descending.

## Experiments (30 FAQs vs. 100 `eval_dev.jsonl` queries)
- **Top-1 accuracy on 50 dev positives (no threshold):** `38 / 50`
- **Positive paraphrase `top1_sim` by language:**
  - English (`n=23`): `mean = 0.733` (`min = 0.325`, `max = 0.949`)
  - Hindi (`n=6`): `mean = 0.764` (`min = 0.507`, `max = 0.922`)
  - Hinglish (`n=21`): `mean = 0.453` (`min = 0.205`, `max = 0.698`)
- **Negative distributions (`top1_sim` & `margin = top1 - top2`):**
  - `hard_negative_stage_mismatch` (`n=6`): `mean = 0.659`, `max = 0.875`, `margin_mean = 0.082`
  - `hard_negative_intent_shift` (`n=18`): `mean = 0.572`, `max = 0.734`, `margin_mean = 0.067`
  - `ambiguous` (`n=8`): `mean = 0.533`, `max = 0.786`, `margin_mean = 0.052`
  - `hard_negative_negation` (`n=6`): `mean = 0.522`, `max = 0.635`, `margin_mean = 0.052`
  - `hard_negative_out_of_scope` (`n=12`): `mean = 0.468`, `max = 0.731`, `margin_mean = 0.035`
- **Key observation:** `ambiguous` and `out_of_scope` queries have noticeably smaller top-1-minus-top-2 margins (`0.052`, `0.035`) than `positive_paraphrase` (`0.108`), while `hard_negative_stage_mismatch` reaches up to `0.875`.


---

# Milestone 3: Vector Store (FAISS)

## Concepts learned
- **`faiss.IndexFlatIP`:** Exact brute-force inner-product search ($\mathcal{O}(N \cdot d)$). With $L_2$-normalized vectors, inner product equals cosine similarity.
- **Positional vs. Business IDs:** FAISS indexes vectors by sequential 0-based integer positions (`0..N-1`). Business IDs (`"FAQ_REFUND_TIMELINE"`) and metadata must be stored in an explicit mapping (`_records[idx]`).
- **Memory layout:** FAISS expects C-contiguous `float32` 2D arrays (`np.ascontiguousarray(..., dtype=np.float32)`).

## Important components (`src/semantic_cache/vector_store.py`)
- `SearchCandidate` — immutable dataclass holding `faq_id`, `canonical_question`, `approved_answer`, `category`, `version`, `similarity`, and `index_position`.
- `FaissVectorStore` — wraps `faiss.IndexFlatIP(dimension)`, tracks `model_name`, validates shapes/counts in `add_items()`, and maps top-K search results back to `SearchCandidate`s.

## Verification
- Verified `FaissVectorStore.search()` matches M2's NumPy `rank_candidates()` oracle on random 384-d unit vectors (`atol=1e-5`).
- Verified all 21 unit tests pass across `test_embeddings.py`, `test_similarity.py`, and `test_vector_store.py`.


---

# Milestone 4: Decision Engine & Guards

## Concepts learned
- **Application-level Decision Engine:** Decoupled from FAISS so safety rules can be configured, tested, and ablated independently of vector retrieval.
- **Three-stage safety gating:** (1) similarity threshold ($\text{sim}_1 \ge \tau$), (2) top-two margin ($\text{sim}_1 - \text{sim}_2 \ge \delta$), and (3) polarity/negation mismatch check.
- **Word-boundary tokenization for Unicode:** Using whitespace splitting + boundary punctuation stripping preserves Devanagari combining marks (`नहीं`) and English contractions (`don't`), avoiding regex `\w+` splitting bugs.

## Important components
- `src/semantic_cache/guards.py`: `find_negation_tokens()`, `check_polarity_mismatch()` across English, Hinglish, and Hindi.
- `src/semantic_cache/decision_engine.py`: `DecisionConfig`, `DecisionResult`, `DecisionEngine.evaluate()`.

## Known limitations
- The keyword-based polarity guard is a conservative heuristic, not a full NLI parser; queries using negation affirmatively (e.g., *"hasn't shipped yet"* vs *"before it has been shipped"*) can be rejected as false negatives. We will measure this exact trade-off in M5.


---

# Milestone 5: Evaluation Engine

## Concepts learned
- **Retrieval-aware confusion matrix:** A predicted `hit` on a positive query is a `TP` only if `matched_faq_id == expected_faq_id`; otherwise it is a `wrong_faq_hit` (`FP`).
- **Threshold selection & holdout discipline:** Swept thresholds and guard ablations on `data/eval_dev.jsonl` (`reports/threshold_sweep.csv`), froze `DecisionConfig(similarity_threshold=0.75, min_margin=0.03, enable_polarity_guard=True)`, and evaluated once on `data/eval_test.jsonl`.

## Dev Sweep Takeaways (`data/eval_dev.jsonl`)
- **Polarity guard ablation:** At `0.75`, `0.80`, and `0.85`, enabling the polarity guard eliminated 1 `wrong_faq_hit` (`1 -> 0`) with 0 loss in `correct_hits`.
- **Margin ablation:** At `0.75`, adding `min_margin=0.03` reduced `unknown_false_hits` from `3 -> 1`, raising Precision from `0.8125` to `0.9167` (`Recall = 0.2200`, `False Hit Rate = 0.0200`).

## Frozen Holdout Results (`data/eval_test.jsonl`, n=100)
- **Config:** `threshold=0.75`, `min_margin=0.03`, `polarity_guard=True`
- **Overall:** `TP=11`, `WrongFAQ=1`, `UnknownFalseHit=1`, `FN=38`, `TN=49` | **Precision:** `0.8462` | **Recall:** `0.2245` | **False Hit Rate:** `0.0392`
- **Latency (after warmup):** `p50 = 4.96 ms`, `p95 = 5.87 ms`
- **By Language:**
  - English (`n=60`): `TP=8, FP=2, FN=16, TN=34` (`Prec=0.8000`, `Rec=0.3333`)
  - Hindi (`n=12`): `TP=2, FP=0, FN=7, TN=3` (`Prec=1.0000`, `Rec=0.2222`)
  - Hinglish (`n=28`): `TP=1, FP=0, FN=15, TN=12` (`Prec=1.0000`, `Rec=0.0625`)


---

# Milestone 6: LLM Integration & Cache Manager

## Concepts learned
- **Provider abstraction (`LLMProvider`):** Decouples `SemanticCacheManager` from specific LLM backends (`OllamaProvider`, `OpenAICompatibleProvider`, `MockLLMProvider`).
- **Controlled fallback & V1 invariant:** Cache misses route to the LLM with a strict anti-hallucination system prompt, and LLM outputs are never auto-inserted into the approved FAQ index.
- **Graceful degradation & TTL hygiene:** Expired FAQs (`expires_at <= now`) are excluded at index build time, and `LLMProviderError` degrades safely to `SAFE_FALLBACK_MESSAGE`.

## Important components
- `src/semantic_cache/llm_provider.py`: `LLMProvider`, `LLMResponse`, `LLMProviderError`, `MockLLMProvider`, `OllamaProvider`, `OpenAICompatibleProvider`.
- `src/semantic_cache/cache_manager.py`: `CacheResponse`, `SemanticCacheManager.query()`.
- `.env.example`: Environment configuration template for thresholds and LLM providers.



---

# Milestone 7: API, Observability & Live Benchmarking

## Concepts learned
- **FastAPI `lifespan`:** Loads and warms up `SentenceTransformer` + FAISS once at startup rather than per HTTP request.
- **Consumer-safe API contracts:** `QueryResponse` exposes `answer`, `decision`, `cache_hit`, `matched_faq_id`, `similarity`, and `latency_ms` while keeping internal debug fields (`margin`, `reason`, vector positions) in server-side logs only.
- **PII Redaction:** `redact_pii()` masks emails, 10-digit phone numbers, and order IDs (`ORD-...`) before writing JSONL telemetry to `logs/requests.jsonl`.

## Live Benchmark Results (Groq `openai/gpt-oss-20b`, 16-query holdout sample)
- **Direct LLM (no cache):** `p50 = 645.39 ms`, `p95 = 2100.15 ms`, `mean = 807.95 ms`, `total_tokens = 5053`, `errors = 0`.
- **Semantic Cache Hit only:** `p50 = 5.18 ms`, `p95 = 5.24 ms`, `0 tokens` (~125x faster than Direct LLM p50).
- **Semantic Cache Miss only:** `p50 = 721.94 ms`, `p95 = 1748.67 ms`, `mean = 857.30 ms`.
- **Overall Hybrid Workload:** `accepted_hits = 2`, `correct_hits = 2`, `llm_call_reduction_pct = 12.5%`, `total_tokens = 4633`.


---

# Milestone 9: Production Extension (Redis + RedisVL & Multi-Tenancy)

## Concepts learned
- **Distributed vs. In-Process Vector Stores:** FAISS (`IndexFlatIP`) is sub-millisecond in-process RAM, whereas Redis + RediSearch/RedisVL provides shared state across stateless FastAPI workers, native key TTL, and `@tenant_id` tag pre-filtering.
- **Multi-Tenant Isolation:** Both `FaissVectorStore` and `RedisVectorStore` enforce `tenant_id` isolation so Tenant A can never retrieve Tenant B's answers.
- **Cosine Distance vs. Similarity:** RediSearch returns `vector_distance = 1 - cosine_similarity`; `RedisVectorStore` converts it back to `1.0 - distance` to preserve `DecisionEngine`'s `[0.0, 1.0]` contract.

## Important components
- `src/semantic_cache/vector_store.py`: Added `tenant_id` extraction and `search(..., tenant_id=...)` isolation.
- `src/semantic_cache/redis_store.py`: `build_redis_schema()` and `RedisVectorStore` (`add_items` with TTL, `search` with `Tag("tenant_id")`, `invalidate_faq`).
- `docs/FAISS_VS_REDIS.md`: Architectural trade-off matrix comparing FAISS vs. Redis + RedisVL.



---

# Version 2: Dynamic Semantic Response Cache

## Architecture
- **Two-tier lookup:** Tier 1 searches the 30 curated FAQs (`FaissVectorStore`); only on a Tier 1 miss does Tier 2 search previously cached LLM responses (`RedisVectorStore` with TTL + `tenant_id`).
- **Cache-admission safety (`src/semantic_cache/admission.py`):** Rejects `safe_fallback` errors, short/long outliers, and any query or answer containing PII (emails, phone numbers, order IDs).
- **Live Redis Stack verification:** Verified `DynamicCacheManager` end-to-end against `redis/redis-stack-server` on `localhost:6379` (Tier 1 priority, Tier 2 admission & repeat hit with 0 LLM calls, PII rejection, and automatic 3s TTL expiration).
