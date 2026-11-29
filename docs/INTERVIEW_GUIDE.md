# Interview & Architecture Guide: Semantic FAQ Cache

## 1. Elevator Pitch (30 seconds)
> "I built a safety-gated Semantic FAQ Cache for e-commerce support in Python using `paraphrase-multilingual-MiniLM-L12-v2`, FAISS `IndexFlatIP`, and FastAPI. Unlike naive vector caches that only check a similarity threshold, my system decouples retrieval from an application-level Decision Engine that enforces a top-two ambiguity margin and a multilingual polarity guard. On a 100-query holdout set with hard negatives, it achieved 84.62% precision with only 2 false hits, and on live Groq benchmarks, cache hits resolved in 5.18 ms median latency vs. 645.39 ms for direct LLM calls."

## 2. Key Technical Questions & Answers

### Why normalize vectors before using `faiss.IndexFlatIP`?
Cosine similarity is $\frac{A \cdot B}{\|A\|_2 \|B\|_2}$. By $L_2$-normalizing every embedding vector to unit length ($\|v\|_2 = 1.0$), the denominator becomes $1$, so inner product (`IndexFlatIP`) equals exact cosine similarity without recomputing norms at query time.

### Why didn't you let FAISS make the hit/miss decision?
Vector databases only rank nearest neighbors; they will always return a `top_1` match even for out-of-scope or contradictory queries. Our `DecisionEngine` owns safety independently of the vector store: it checks threshold ($\ge 0.75$), top-2 margin ($\ge 0.03$), and negation polarity.

### Why did your polarity guard and margin rule matter?
In our dev ablation (`reports/threshold_sweep.csv`), enabling the polarity guard at `0.75` eliminated a wrong FAQ hit (`1 -> 0`) with zero recall loss, and adding `min_margin = 0.03` cut unknown false hits from `3 -> 1`, raising dev precision from `0.8125` to `0.9167`.

### Why was Hinglish recall low (6.25%)?
Inspecting SentencePiece tokens showed `paraphrase-multilingual-MiniLM-L12-v2` handles Devanagari Hindi cleanly (`mean sim = 0.764`), but fragments Romanized Hinglish (`"wapas"` $\rightarrow$ `'▁wa', 'pas'`). Because we sliced metrics by language instead of hiding behind an aggregate average, we caught this immediately and kept false hits at `0` on Hinglish.

