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
