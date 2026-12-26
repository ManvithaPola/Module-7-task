# SEARCH-101 - risks and next steps

Items are split into **observed** (found while building or visible in the data/code today) and **possible** (not seen, plausible).
Measured failures from a real run are listed in `MANAGER_NOTE.md` ("Where it fails"), not here.

## Observed risks

| # | Risk | Evidence | What I would do |
|---|---|---|---|
| 1 | Evidence is thin: 38 documents, 16 questions, one or two relevant documents each. A good Recall@5 does not predict quality on thousands of documents. | dataset and `eval_questions.json` | Grow the corpus, collect real employee queries, label 100+ questions, re-run `python -m search101.evaluation` on every change. |
| 2 | Company B has only 8 documents, so a top-5 covers most of its corpus and its Recall@5 is easy to score. | `documents.json` (30 vs 8 per tenant) | Judge quality mainly on Company A / larger tenants; report per-tenant numbers (already done). |
| 3 | The starter notebook labelled relevant documents across both companies (e.g. HR001 is A, HR007 is B). With enforced isolation those labels cannot be reached by one caller. | starter `EVAL` cell | Replaced by tenant-aware labels (done). Reviewers should not reuse the starter labels. |
| 4 | API keys are a static `API_KEYS` environment mapping: no rotation, expiry, hashing, rate limiting or per-key audit trail. Whoever holds a key *is* that tenant. | `config.parse_api_keys`, `api.py` | Move to a secrets manager / identity provider (signed tokens carrying the tenant), add rotation and rate limits, log key id (not value) per request. |
| 5 | Offline tests use fakes (`mongomock`, stub embedding client). `mongomock` is not compatible with the newest `pymongo` bulk operations, so a tiny shim is used in `tests/conftest.py`. Atlas-specific behaviour (`$vectorSearch`, filters, index build) is only proven by the live scripts. | `tests/conftest.py` | Run `python -m search101.acceptance` in CI against a disposable Atlas project before every release. |
| 6 | Filter allow-lists (department, country) are constants; a new department in the data would be rejected by the API until the constant is updated. | `config.py`; `test_dataset_and_config.py` fails on drift | Derive allowed values from the data or a reference table. |
| 7 | Adding a new filterable field (e.g. `document_type`, `language`) requires a vector-index change; the index builds asynchronously. | `index.index_definition` | Use `python -m search101.index` (updates the definition, waits until queryable); plan the rebuild window. |
| 8 | Documents that disappear from `documents.json` stay searchable (reported as `orphans_in_collection`, deliberately not deleted). | `ingest.py` | Add an explicit, reviewed "retire document" step before go-live. |
| 9 | The Gemini API is on the request path: every search needs one embedding call (rate limits, outages, cost). Retries are bounded (6) and surface as HTTP 502. | `embeddings.py` | Monitor embedding latency/error rate; consider a small cache for repeated queries; confirm the paid-tier quota. |
| 10 | `numCandidates=100` is larger than the whole corpus, so ANN is effectively exhaustive today. It says nothing about HNSW behaviour at scale. | `results/ann_vs_enn_summary.csv` once generated | Re-run the ANN-vs-exact comparison when the corpus is 100x larger and re-pick the setting. |

## Possible risks (not observed)

* A different embedding model with the same dimension silently returns wrong results (demonstrated in notebook section 11).
* Query text or retrieved content could be logged by a future middleware and leak into logs; nothing is logged today.
* Documents longer than the embedding model's input limit would be truncated; today every document is a few sentences.
* Very restrictive filters (department + country + tenant) leave few candidates; ANN can return fewer than `k` results.
  The ANN-vs-exact table reports any such "short lists".

## Next steps (priority order)

1. Run the live commands in `README.md`, read `MANAGER_NOTE.md`, fix anything `acceptance` reports as FAIL.
2. Replace static API keys with real authentication (risk 4) before any non-pilot use.
3. Add monitoring: p50/p95 per stage, zero-result rate, embedding error/retry rate, 401 and 422 rates, tenant-leak guard hits (must be 0).
4. More documents and real queries; extend the labelled set; track Recall@5 per tenant and per department.
5. Evaluate a newer or larger embedding model by re-embedding into a **new** collection and index, comparing Recall@5 and latency
   on the same frozen labels, then switching (never mixing models in one index).
6. Re-measure ANN vs exact at realistic size and fix `numCandidates` from that evidence.
7. Only if Recall@5 is not enough after the above: consider hybrid keyword + vector search or a reranker (out of scope for this ticket).
