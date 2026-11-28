# PROJECT CONTEXT: Semantic FAQ Cache

## 1. Project Identity

**Project Name:** Semantic FAQ Cache for Customer Support

**Project Type:** AI Engineering / NLP / Semantic Search / Backend Engineering

**Primary Language:** Python

**Primary Objective:**

Build an intelligent semantic FAQ caching system that recognizes when two questions have the same meaning, retrieves the appropriate approved answer, and avoids unnecessary LLM calls.

The system must understand semantic similarity rather than relying on exact string matching.

Example:

- "When will I receive my refund?"
- "How long does a refund take?"
- "Refund kab tak milega?"
- "Mera paisa wapas kab aayega?"

These questions can express the same intent despite different wording and language.

The system should identify this relationship and return the correct FAQ answer.

However, similar wording does not always imply identical intent. Incorrect matches must be rejected.

**Core engineering objective:**

Maximize correct cache reuse while minimizing false hits.

---

## 2. Problem Statement

Traditional exact-match caches require an incoming question to match a previously stored question.

For example:

Stored question:
"When will my refund arrive?"

Incoming question:
"How long does the refund take?"

An exact-match cache treats these as different questions.

A semantic cache converts questions into vector embeddings and compares their semantic similarity.

When an incoming question is sufficiently similar to a stored question, the system can reuse its approved answer.

The challenge is deciding whether a match is actually safe.

For example:

- "Will I receive a refund?"
- "Will I not receive a refund?"

These questions can have high semantic similarity despite expressing different meanings.

The system must therefore combine vector similarity with additional decision rules.

---

## 3. Domain

**Selected domain: E-commerce customer support.**

Why:

- Repeated customer questions.
- Similar questions expressed in different languages.
- Clear FAQ categories.
- Realistic cache-hit and cache-miss scenarios.
- Useful opportunities for testing semantic ambiguity.

Initial FAQ categories:

1. Refund processing.
2. Refund eligibility.
3. Order cancellation.
4. Order tracking.
5. Delivery timelines.
6. Shipping charges.
7. Return policy.
8. Exchange policy.
9. Payment failures.
10. Payment methods.
11. Account management.
12. Offers and discounts.
13. Product availability.
14. Warranty and damaged products.
15. Customer support.

Create approximately 30 canonical FAQs distributed across these categories.

Each FAQ must have:

- Unique FAQ ID.
- Canonical question.
- Approved answer.
- Category.
- Language.
- Version.
- Optional expiration information.

Use fictional, internally consistent e-commerce policies. Do not represent invented policies as those of a real company.

---

## 4. Project Scope

### Version 1: Approved Semantic FAQ Cache

Build a semantic retrieval engine using a preloaded collection of 30 approved FAQs.

Each FAQ is embedded and indexed.

Incoming questions are embedded and compared with the indexed FAQ questions.

The decision engine determines whether the best candidate is sufficiently reliable.

If accepted:
- Return the approved FAQ answer.
- Record a cache hit.
- Record the matching FAQ ID and similarity score.

If rejected:
- Record a cache miss.
- Invoke a controlled fallback.
- Do not invent unsupported policy information.
- Do not automatically insert the generated response into the approved FAQ index.

Important architectural distinction:

Version 1 uses a preloaded, trusted FAQ collection. It is not an initially empty dynamic response cache.

### Version 2: Dynamic Semantic Response Cache

This will be a later extension.

Explore a second cache that stores previously generated, approved responses.

Request flow:

1. Receive question.
2. Search existing dynamic response cache.
3. Return a safe matching response when available.
4. Otherwise invoke the LLM.
5. Apply cache-admission rules.
6. Store eligible responses with TTL.
7. Reuse approved responses for subsequent equivalent questions.

Do not implement Version 2 until Version 1 is understood, tested and documented.

---

## 5. Technology Stack

Use the following stack progressively.

| Component | Technology |
|---|---|
| Programming language | Python |
| Numerical operations | NumPy |
| Embedding model | Sentence Transformers |
| Initial multilingual model | paraphrase-multilingual-MiniLM-L12-v2 |
| Vector search | FAISS |
| Initial similarity implementation | NumPy |
| API framework | FastAPI |
| Metadata storage | SQLite |
| Logging | Python logging / JSONL |
| Testing | pytest |
| Evaluation | pandas |
| LLM integration | Ollama or an external LLM API |
| Production extension | Redis + RedisVL |

### Important implementation sequence

Do not introduce all technologies immediately.

Follow this sequence:

1. Python fundamentals required for the implementation.
2. NumPy vector operations.
3. Embedding generation using Sentence Transformers.
4. Manual cosine similarity implementation.
5. Vector retrieval using FAISS.
6. Decision engine.
7. Evaluation and benchmarking.
8. FastAPI.
9. LLM integration.
10. Redis and RedisVL as a production extension.

Do not introduce Chroma alongside FAISS without a demonstrated requirement.

Use FAISS as the initial vector retrieval implementation.

---

## 6. Embedding Requirements

Initial model:

`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`

The model is selected because the dataset includes English, Hindi and Hinglish questions.

Investigate:

- What embeddings represent.
- How tokenization works.
- How a sentence becomes a fixed-dimensional vector.
- What the embedding dimensions represent.
- What normalization does.
- How cosine similarity works.
- Why two paraphrases can have similar vectors.
- Why semantically different questions can also have similar vectors.

Implement vector normalization.

For normalized vectors:

`cosine_similarity(A, B) = dot(A, B)`

Verify this mathematically and experimentally.

Do not simply call a library function without understanding what it does.

Also investigate the limitations of multilingual sentence embeddings on Romanized Hinglish.

Do not assume multilingual model support guarantees good Hinglish performance.

---

## 7. Vector Search Requirements

Start with a manual NumPy implementation.

Then implement FAISS.

Initial FAISS index:

`faiss.IndexFlatIP`

Because vectors are normalized, inner product represents cosine similarity.

Understand:

- Vector dimensions.
- Inner product.
- Exact nearest-neighbour search.
- Top-K retrieval.
- Index construction.
- Metadata mapping.
- Search complexity.
- Limitations of flat indexing at scale.

Retrieve at least the top two FAQ candidates.

Store the relationship between FAISS index positions and FAQ IDs.

Never assume a vector index position is the same as a business FAQ ID.

---

## 8. Request Processing Architecture

Expected request flow:

1. Receive incoming question.
2. Validate and normalize the input.
3. Generate its embedding.
4. Retrieve the top two FAQ candidates.
5. Calculate similarity scores.
6. Evaluate the best similarity against a configurable threshold.
7. Evaluate the difference between the first and second candidate scores.
8. Apply polarity/negation checks.
9. Make the final decision.

Possible outcomes:

**CACHE HIT**
- Return approved FAQ answer.
- Record matching FAQ ID.
- Record similarity score.
- Record retrieval and total latency.

**CACHE MISS**
- Do not return an uncertain FAQ answer.
- Invoke the configured fallback.
- Record the miss.
- Record LLM token usage and latency where available.

The vector database must not independently make the final safety decision.

The application-level decision engine owns that responsibility.

---

## 9. Decision Engine

Implement the decision engine independently of the vector database.

It should support:

### A. Similarity threshold

Initial experiment:

- 0.75
- 0.80
- 0.85
- 0.90
- 0.95

Make the threshold configurable.

Do not hardcode one threshold throughout the application.

### B. Top-two candidate ambiguity

Calculate:

`margin = top_1_similarity - top_2_similarity`

Investigate whether a small margin indicates ambiguity.

Make the margin rule configurable.

Measure its effect on false hits and recall.

Do not assume that adding this rule automatically improves the system.

### C. Polarity/negation guard

Implement an initial conservative guard.

Consider:

- not
- no
- never
- nahi
- nahin
- mat

Examples:

- "Refund milega?"
- "Refund nahi milega?"

- "I want to cancel my order."
- "I don't want to cancel my order."

The guard should identify potential polarity mismatches and prevent unsafe cache hits.

Document the limitations.

A keyword-based guard is not a complete natural-language negation detector.

### D. Abstention

When the result is uncertain, reject the match.

A cache miss is preferable to returning an incorrect approved answer.

---

## 10. Evaluation Dataset

Create:

- 30 canonical FAQs.
- 100 positive paraphrase questions.
- 100 negative questions.
- 200 evaluation questions in total.

Include English, Hindi and Hinglish.

Negative examples must include hard negatives, not merely unrelated questions.

Examples:

1. Similar wording with a different intent.
2. Questions with negation.
3. Questions about different stages of a refund.
4. Questions about cancellation versus refund eligibility.
5. Questions with missing context.
6. Questions that genuinely have no corresponding FAQ.

### Dataset split

Development set:
- 50 positive questions.
- 50 negative questions.

Holdout test set:
- 50 positive questions.
- 50 negative questions.

Use the development set for selecting thresholds and decision rules.

Freeze the selected configuration before evaluating the holdout set.

Avoid near-duplicate question leakage between the two sets.

### Dataset format

Use JSONL or JSON with an explicit schema.

Example:

```json
{
  "id": "Q001",
  "question": "Refund kab tak milega?",
  "expected_faq_id": "FAQ_REFUND_TIME",
  "language": "hinglish",
  "category": "paraphrase",
  "difficulty": "easy"
}
```

For unknown questions:

```json
{
  "id": "Q002",
  "question": "Can I change my delivery address after dispatch?",
  "expected_faq_id": null,
  "language": "english",
  "category": "hard_negative",
  "difficulty": "medium"
}
```

Introduce an explicit ambiguous label where a question requires clarification rather than a confident FAQ mapping.

Every evaluation question must have a human-verified expected outcome.

Do not treat automatically generated labels as ground truth.

---

## 11. Evaluation Metrics

Implement a proper evaluation engine.

Track:

- True positives.
- False positives.
- False negatives.
- True negatives.
- Correct FAQ matches.
- Wrong FAQ matches.
- Unknown-question false hits.
- Correct rejections.
- Precision.
- Recall.
- False-hit rate.
- p50 latency.
- p95 latency.

Definitions:

`Precision = TP / (TP + FP)`

`Recall = TP / (TP + FN)`

`False Hit Rate = FP / (FP + TN)`

For this project, count an accepted answer as correct only when the predicted FAQ ID matches the expected FAQ ID.

A wrong FAQ mapping is an incorrect hit.

An accepted answer for a question labelled `none` is an unknown-question false hit.

Choose the threshold by maximizing recall subject to a predefined precision and false-hit constraint.

Do not choose the threshold based on hit rate alone.

### Threshold report

Generate a CSV table containing:

- Threshold.
- Correct hits.
- Wrong FAQ hits.
- Unknown false hits.
- Misses.
- Precision.
- Recall.
- False-hit rate.
- p50 latency.
- p95 latency.

Include the ambiguity and polarity guard experiments separately.

---

## 12. Benchmarking

Compare:

1. Direct LLM response.
2. Semantic cache hit.
3. Semantic cache miss.

Measure:

- Embedding generation time.
- Vector search time.
- Decision-engine time.
- End-to-end latency.
- LLM latency.
- LLM token usage.
- Cache hit rate.
- Correct cache reuse rate.
- LLM calls avoided.

Report:

- Mean latency.
- p50 latency.
- p95 latency.

Warm up models before measuring.

Separate model-loading time from request latency.

Use the same test workload for comparisons.

For LLM-call reduction:

`LLM Call Reduction = (Accepted Cache Hits / Total Requests) * 100`

Also report:

`Correct Cache Reuse = (Correct Cache Hits / Total Requests) * 100`

Never use false hits to inflate optimization results.

---

## 13. Cache Hygiene and Reliability

Implement:

### TTL
- Entries must support expiration.
- Expiry must be configurable.
- Treat time-sensitive information carefully.

### Invalidation
- Support explicit invalidation when FAQ policies change.
- Use FAQ versions.
- Do not rely on TTL alone for changed policies.

### Personal data
- Never share user-specific answers across users.
- Never put names, order IDs or personal information into the shared FAQ cache.
- Redact sensitive information from logs.

### Model versioning
- Record the embedding model name and version.
- Rebuild the vector index when embeddings change.
- Never compare vectors generated by incompatible embedding models.

### Multi-tenancy
- Design the metadata schema so a tenant identifier can be introduced.
- Later investigate isolated retrieval per tenant.

---

## 14. Backend Requirements

After the core retrieval engine works, expose it through FastAPI.

Initial endpoint:

`POST /query`

Input example:

```json
{
  "question": "Refund kab tak milega?"
}
```

Example response:

```json
{
  "answer": "Approved refund answer...",
  "decision": "hit",
  "cache_hit": true,
  "matched_faq_id": "FAQ_REFUND_TIME",
  "similarity": 0.89,
  "latency_ms": 12.4
}
```

The numbers above are illustrative, not measured performance targets.

Also provide:

- Input validation.
- Error handling.
- Health endpoint.
- Structured logging.
- Clear API documentation.

Do not expose unnecessary internal implementation details to normal API consumers.

---

## 15. Project Structure

Build the repository incrementally.

Suggested target structure:

```text
semantic-faq-cache/
│
├── data/
│   ├── faqs.json
│   ├── eval_dev.jsonl
│   └── eval_test.jsonl
│
├── src/
│   └── semantic_cache/
│       ├── embeddings.py
│       ├── similarity.py
│       ├── vector_store.py
│       ├── cache_manager.py
│       ├── decision_engine.py
│       ├── guards.py
│       ├── evaluator.py
│       ├── metrics.py
│       ├── llm_provider.py
│       ├── api.py
│       └── logging_config.py
│
├── tests/
│   ├── test_embeddings.py
│   ├── test_similarity.py
│   ├── test_vector_store.py
│   ├── test_guards.py
│   └── test_decision_engine.py
│
├── reports/
│   ├── threshold_sweep.csv
│   └── benchmark_results.json
│
├── docs/
│
├── AI_LEARNING_RULES.md
├── PROJECT_CONTEXT.md
├── README.md
├── requirements.txt
└── .env.example
```

This is the intended eventual structure, not a requirement to create every file immediately.

---

## 16. Development Milestones

Implement in this order.

### M0 — Problem Definition and Dataset
- Understand semantic caching.
- Define the FAQ taxonomy.
- Create 30 canonical FAQs.
- Define the evaluation schema.
- Create development and holdout datasets.
- Verify labels.

### M1 — Embedding Engine
- Learn embeddings.
- Implement text preprocessing.
- Load Sentence Transformers.
- Generate embeddings.
- Inspect vector dimensions.
- Implement normalization.
- Test English and Hinglish examples.

### M2 — Similarity Engine
- Implement cosine similarity using NumPy.
- Manually verify calculations.
- Investigate similarity distributions.
- Test similar and unrelated questions.

### M3 — Vector Store
- Learn FAISS.
- Implement `IndexFlatIP`.
- Insert normalized vectors.
- Retrieve top-K matches.
- Map vector positions to FAQ IDs.

### M4 — Decision Engine
- Implement configurable similarity thresholds.
- Implement top-two ambiguity checking.
- Implement polarity guard.
- Implement abstention.
- Write unit tests.

### M5 — Evaluation Engine
- Run threshold sweeps.
- Generate confusion matrices.
- Calculate precision and recall.
- Evaluate false hits.
- Produce CSV reports.
- Evaluate the frozen configuration on holdout data.

### M6 — LLM Integration
- Understand LLM inference.
- Integrate a configurable provider.
- Implement controlled fallback.
- Track tokens and latency.
- Handle provider errors.

### M7 — API and Observability
- Implement FastAPI.
- Build the request pipeline.
- Add structured logs.
- Validate API behaviour.
- Benchmark end-to-end performance.

### M8 — Documentation and Demonstration
- Architecture diagram.
- Technical documentation.
- Threshold report.
- Benchmark report.
- Reproducible installation instructions.
- Demo video.
- Interview explanations.

### M9 — Production Extension
- Explore Redis.
- Explore RedisVL SemanticCache.
- Implement TTL.
- Explore multi-tenancy.
- Compare FAISS and Redis-based approaches.
- Explore concurrency and scaling.

Do not skip milestones.

---

## 17. Engineering Quality Requirements

The implementation must:

- Use modular Python code.
- Have clear function responsibilities.
- Use type hints where appropriate.
- Validate input.
- Handle errors explicitly.
- Avoid unnecessary abstractions.
- Use configurable thresholds.
- Include unit tests.
- Keep evaluation reproducible.
- Avoid hardcoded benchmark results.
- Avoid fabricated performance claims.
- Maintain clear separation between business logic and infrastructure.

Explain complexity and performance implications when relevant.

---

## 18. Final README Requirements

The README must include:

1. Project overview.
2. Problem statement.
3. Architecture diagram.
4. Request lifecycle.
5. Technology choices.
6. Embedding model explanation.
7. Similarity calculation explanation.
8. Decision-engine design.
9. Evaluation methodology.
10. Threshold sweep results.
11. Benchmark results.
12. Known limitations.
13. Installation instructions.
14. API usage.
15. Future improvements.

Include a measured result statement:

"Cache hit precision: X%, recall: Y%, threshold: T, false hits: F on N held-out queries. LLM calls reduced by Z%. Median latency decreased from A ms to B ms under the documented benchmark conditions."

Only use actual measurements.

---

## 19. Definition of Done

The project is complete only when:

1. The semantic retrieval engine works.
2. The embedding pipeline is understood and tested.
3. FAISS returns correct nearest candidates.
4. The decision engine rejects unsafe matches.
5. The evaluation dataset is labelled and validated.
6. Threshold selection is reproducible.
7. Holdout evaluation is complete.
8. Benchmark results are measured.
9. FastAPI integration works.
10. Unit tests pass.
11. Documentation is complete.
12. The developer can explain the architecture, implementation, limitations and trade-offs independently.

The project is not complete merely because the application runs.

---

## 20. Working Instructions for Antigravity

Follow `AI_LEARNING_RULES.md` throughout this project.

Your role:

- Technical mentor.
- Pair programmer.
- Architecture reviewer.
- Debugging assistant.
- Code reviewer.
- Learning facilitator.

My role:

- Understand the concepts.
- Make engineering decisions.
- Review code.
- Run experiments.
- Validate test results.
- Approve implementation.

Before every milestone:

1. Explain the objective.
2. Explain prerequisite concepts.
3. Explain the proposed approach.
4. Present alternatives and trade-offs.
5. Break work into small tasks.
6. Explain expected output.

During implementation:

1. Implement one logical component at a time.
2. Explain important code blocks.
3. Explain library abstractions.
4. Explain internal processing.
5. Explain errors and edge cases.
6. Do not silently modify unrelated files.

After implementation:

1. Explain what changed.
2. Explain why it changed.
3. Explain how it works.
4. Show tests actually executed.
5. Show actual outputs.
6. Explain performance implications.
7. Update relevant documentation.
8. List unresolved questions.

Never claim that a test passed unless it was actually executed.

Never invent benchmark results.

Never skip learning explanations.

Never implement all milestones in one operation.

The code must remain understandable to the developer.

---

## 21. Immediate Starting Instruction

We are starting with M0: Problem Definition and Dataset.

Do not start implementing Python code yet.

First:

1. Read this entire project context.
2. Read `AI_LEARNING_RULES.md`.
3. Explain your understanding of the project's objective.
4. Explain the difference between semantic FAQ retrieval and dynamic semantic response caching.
5. Explain the M0 deliverables.
6. Propose a detailed FAQ taxonomy for the e-commerce domain.
7. Propose a schema for canonical FAQs.
8. Propose a schema for labelled evaluation questions.
9. Explain how to construct positive examples, hard negatives and ambiguous examples.
10. Explain how to prevent evaluation-data leakage.
11. Give examples of expected labels and explain why they are correct.
12. Present an M0 acceptance checklist.

Do not generate all 30 FAQs or the complete evaluation dataset immediately.

First present the proposed design and sample records. Let me examine the design and understand the reasoning.

Do not modify files, install dependencies or implement anything until I explicitly approve the M0 design.

**First priority: help me understand the problem and define a rigorous dataset.**

We are building engineering knowledge, not merely producing a working demo.