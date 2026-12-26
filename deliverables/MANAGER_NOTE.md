# SEARCH-101 - note for the manager
*Generated 2026-12-10 17:27 UTC from `results/`. Model: `gemini-embedding-001`, 768 dimensions, cosine; same model, task-typed (document vs query) and L2-normalised for documents and queries.*

**What was built.** Semantic search over the 38 company documents: Gemini embeddings stored in MongoDB Atlas, searched with `$vectorSearch`, exposed as `POST /search` (top 5 by meaning, optional department/country filters). Loading is idempotent (unique `document_id`, content hash). Retrieval only; no language model.

**Tenant isolation.** The tenant is looked up from the `X-API-Key` on the server and added to the `$vectorSearch` pre-filter of every query. The body cannot carry a tenant (`tenant_id` -> HTTP 422), and a wrong or missing key gives 401. Acceptance results: AC1 PASS, AC2 PASS, AC3 PASS, AC4 PASS, AC5 PASS, AC6 PASS, AC7 PASS, API PASS, data PASS, filters PASS, index PASS.

**Numbers.**

| measure | value |
|---|---|
| Recall@5 (16 questions labelled before any search) | **0.9792** (company_A: 0.9667 on 10, company_B: 1.0 on 6) |
| Embedding API latency p50 / p95 | 412.76 / 512.88 ms |
| MongoDB search latency p50 / p95 | 88.56 / 105.41 ms (Atlas `ping` for comparison: p50 102.36 ms; not a strict floor) |
| End-to-end p50 / p95 | 503.62 / 584.29 ms; the embedding call is about 82% of the p50 |
| ANN vs exact (`numCandidates`=100) | overlap@5 1.0 (min 1.0); search p50 31.44 ms vs exact 55.38 ms |

Latency: 80 samples (16 questions x 5 repeats), 3 warm-up searches discarded, linear-interpolation percentiles, 0 embedding retries during the run. 'MongoDB' time is measured from the client, so it includes the network round trip.

**ANN vs exact.** Setting recommended: `numCandidates=100` (20 x top-k). The smallest tested setting that matched exact search on every question was 5. Search time varies a lot from call to call (see `results/ann_vs_enn_raw.csv`), so the p50 gap between ANN and exact is not claimed as a speed-up. With 38 documents the graph is tiny, so this says little about large collections; re-measure as the corpus grows.

**Where it fails.** 
Questions where a labelled relevant document was not in the top 5:
- q01 "How do I take vacation?" (company_A): missed ['HR002'], retrieved ['HR003', 'HR001', 'HR004', 'HR006', 'FIN003']
- Why: the question is generic ('vacation') and the paid-leave documents are close in meaning to sick leave and parental leave. 'Paid time off (USA)' 0.857 and 'Applying for annual leave' 0.842 ranked first, but 'Sick leave' 0.822 and 'Parental leave' 0.813 outranked 'Annual leave entitlement (India)', which describes the entitlement rather than 'taking' leave. It still passes AC1 (2 of the top 3 are labelled vacation documents), but a user wanting the India entitlement would not see it in the top 5. Fixing this needs more documents/queries or a better model, not a setting change.

**Recommendation: SHIP WITH CONDITIONS** (all seven acceptance criteria passed and Recall@5 is above the pre-set minimum).
Conditions: keep the corpus-size and question-set caveats in view; rotate and store API keys in a secret manager; add monitoring (zero-result rate, p95 latency, embedding errors) before wider rollout; re-run `python -m search101.evaluation` after any document or model change. Details: `deliverables/RISKS_AND_NEXT_STEPS.md`.

*Thresholds fixed before measuring: Recall@5 >= 0.7; AC1, AC2, AC3, AC7 must pass.*
