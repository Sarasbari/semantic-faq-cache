# FAISS vs. Redis + RedisVL: Production Comparison (M9)

| Dimension | FAISS (`IndexFlatIP`) | Redis + RedisVL (`SearchIndex`) |
|---|---|---|
| **Deployment Model** | In-process C++ library inside Python RAM | Dedicated networked in-memory server (RediSearch) |
| **Search Latency** | ~0.1 ms (zero network hop) | ~1–3 ms (local network round-trip) |
| **Multi-Worker Sharing** | None (each Uvicorn worker has an isolated copy) | Shared across all stateless API workers |
| **TTL & Expiration** | Manual filtering at load time | Native per-key Redis TTL (`EXPIRE`) |
| **Explicit Invalidation** | Requires rebuilding or masking the flat index | Instant `DEL` by `faq:{tenant_id}:{faq_id}` |
| **Multi-Tenancy** | Post-search or full-scan filtering in Python | Native `@tenant_id:{...}` tag pre-filtering in C |
| **Best Fit** | V1 curated static FAQs (<10k items), single node | V2 dynamic response cache, multi-worker & multi-tenant |

