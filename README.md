# SEARCH-101 - semantic search over company documents (Module 7)

Plain-language question in, top-5 documents by meaning out. Gemini embeddings, MongoDB Atlas Vector Search, FastAPI.
Retrieval only: no language model writes answers. Company B can never see Company A's documents (and vice versa).

| Recorded setting | Value |
|---|---|
| Embedding model | `gemini-embedding-001` (same for documents and queries) |
| Dimensions | `768` (`output_dimensionality`; equals `numDimensions` in the index) |
| Task types | documents `RETRIEVAL_DOCUMENT`, queries `RETRIEVAL_QUERY`; vectors L2-normalised |
| Text embedded per document | `"{title}. {content}"` |
| Similarity | cosine (Atlas score = (1 + cosine) / 2) |
| Database / collection / index | `enterprise_ai` / `documents` / `vector_index` (from `.env`) |
| ANN setting used by the API | `numCandidates = 100` (20 x top-k); chosen/verified by `results/` (see manager note) |

**Status of this hand-over.** Run end to end on 2026-12-10 against a real Atlas M0 cluster and the Gemini API: 102 offline tests pass; live ingest (first load: 38 inserted, 1 embedding request; second load: 0 embedding requests, 38 documents); index created and queryable; `python -m search101.acceptance` -> 12 PASS, 0 FAIL, 0 BLOCKED. Measured numbers are in `results/summary.md` and `deliverables/MANAGER_NOTE.md` (Recall@5 0.9792 on 16 questions). Re-run the commands below to reproduce; timings will differ with your network.

## Layout

```
api.py                         uvicorn entry point  (uvicorn api:app)
search101/config.py            .env loading + validation (secret-safe errors), allow-lists, defaults
search101/dataset.py           load + validate documents.json
search101/embeddings.py        Gemini client: batching, bounded retries, call counter, normalisation
search101/ingest.py            idempotent load (unique index + upsert + content hash)    python -m search101.ingest
search101/index.py             create/update the vector index, wait until queryable      python -m search101.index
search101/search.py            $vectorSearch with mandatory tenant pre-filter
search101/api.py               POST /search, API key -> tenant on the server
search101/evaluation.py        Recall@5, p50/p95 latency, ANN vs exact                   python -m search101.evaluation
search101/acceptance.py        live checks for AC1-AC7 + filters + API shape            python -m search101.acceptance
search101/report.py            renders deliverables/MANAGER_NOTE.md from results/        python -m search101.report
evaluation/eval_questions.json 16 labelled questions (frozen; see LABELS_FROZEN.md, labels.sha256)
tests/                         102 offline tests (no network, no keys)
Vector_Search_Assignment.ipynb completed notebook (calls the package; run from this folder)
deliverables/                  MANAGER_NOTE.md (generated), RISKS_AND_NEXT_STEPS.md
results/                       generated evidence: CSV / JSON / Markdown
```

## Prerequisites

* Python 3.10+ (developed on 3.13), a MongoDB Atlas cluster with Vector Search (a free M0 works; it allows 3 search indexes),
  your IP address on the Atlas network access list, a Gemini API key.
* Windows PowerShell commands are shown; on macOS/Linux use `python3`, `source .venv/bin/activate` and `cp`.

## Run from a clean setup

```powershell
# 1. environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt

# 2. secrets: copy the template and fill it in. .env is git-ignored. Never paste keys into code, notebooks or chat.
copy env.template .env
python -c "import secrets; print(secrets.token_urlsafe(32))"     # run twice; use the two values as the API keys
#   .env:  API_KEYS=<key-a>:company_A,<key-b>:company_B     (each key at least 16 characters)

# 3. offline tests (no network, no keys needed)
python -m pytest
```
Expected: `102 passed`.

```powershell
# 4. validate the dataset
python -m search101.dataset
```
Expected: `documents.json is valid.` and a JSON summary: 38 documents; tenants company_A 30 / company_B 8; departments HR 10,
IT 9, Finance 8, Operations 6, Engineering 5; countries India 30 / USA 8.

```powershell
# 5. load the data - run it TWICE (this is acceptance criterion 3)
python -m search101.ingest
python -m search101.ingest
```
Expected (not yet observed by the author): first run `inserted: 38`, `embedding_requests: 1`, `texts_embedded: 38`,
`documents_in_collection: 38`; second run `inserted: 0`, `unchanged: 38`, **`embedding_requests: 0`**, `documents_in_collection: 38`.
Every run is appended to `results/ingest_log.jsonl`.

```powershell
# 6. vector index (asynchronous in Atlas; the command waits until it is queryable and covers every document)
python -m search101.index
```
Expected: `Index 'vector_index' on enterprise_ai.documents: created, queryable, 38 documents searchable` (a free cluster can take a
few minutes) followed by the definition: `embedding` vector, 768 dimensions, cosine, plus filter fields `department`, `country`,
`tenant_id`, `document_type`. On a re-run the action is `unchanged`.

```powershell
# 7. evaluation: Recall@5, latency, ANN vs exact          (about 115 embedding calls, a few minutes; Gemini rate limits are retried automatically)
python -m search101.evaluation
```
Expected: three progress lines, then a Markdown summary and the files in `results/` listed below.

```powershell
# 8. live acceptance checks (AC1-AC7)
python -m search101.acceptance
```
Expected: one line per check, `[PASS   ]`, ending in `{'PASS': 12, 'FAIL': 0, 'BLOCKED': 0}` if everything passes (it writes
`results/acceptance.json`; exit code 1 if any check fails). Any `FAIL` must be diagnosed, not skipped.

```powershell
# 9. manager note from the measured files
python -m search101.report
```
Expected: `Wrote ...\deliverables\MANAGER_NOTE.md`. Read it, complete the "Why" line if it lists misses, and edit anything you disagree with.

```powershell
# 10. serve the API
uvicorn api:app --port 8000
```
Expected: `Uvicorn running on http://127.0.0.1:8000`. Interactive docs at `/docs`.

### Calling the API (placeholder key - use your own from `.env`)

```powershell
$body = '{"query":"How do I take vacation?","department":"HR","k":5}'
curl.exe -s -X POST http://127.0.0.1:8000/search -H "Content-Type: application/json" -H "X-API-Key: <key-a>" -d $body
```
```bash
curl -s -X POST http://127.0.0.1:8000/search -H "Content-Type: application/json" -H "X-API-Key: <key-a>" \
     -d '{"query":"How do I take vacation?","department":"HR","k":5}'
```
Request fields: `query` (3-500 chars, required), `department` (HR, IT, Finance, Operations, Engineering), `country` (India, USA),
`k` (1-20, default 5), `exact` (default false). Anything else - in particular `tenant_id` - is rejected with **422**.
A wrong, empty or missing key returns **401**. Response: `results[]` (`document_id, title, content, department, country,
tenant_id, document_type, score`), `mode`, `count`, `timing` (`embed_ms`, `search_ms`, `total_ms`).

## What each acceptance criterion maps to

| AC | Requirement | Code | Offline test | Live evidence |
|---|---|---|---|---|
| 1 | "How do I take vacation?" -> leave policies in top 3 | `search.py`, `embeddings.py` | task types / dimension tests | `acceptance` AC1, `results/retrieval_raw.json` (q01, q02) |
| 2 | Company B never sees Company A (also with body `tenant_id`) | `search.build_pipeline` (tenant clause inside `$vectorSearch.filter`), `api.py`, `extra="forbid"` | `test_search.py` (tenant in every pipeline, leak guard), `test_api.py` (422, tenant from key) | `acceptance` AC2: both directions, body / query-string / header attempts |
| 3 | Re-run = 38 documents, zero embedding calls | `ingest.py` (unique index, upsert, content hash) | `test_ingest.py` | `acceptance` AC3, `results/ingest_log.jsonl` |
| 4 | Recall@5 on >= 8 pre-labelled questions | `evaluation.run_recall`, `evaluation/eval_questions.json` | `test_evaluation.py` (metric, labels frozen) | `results/recall_at_5.csv`, `retrieval_raw.json` |
| 5 | p50/p95, embedding vs database | `evaluation.run_latency`, `Searcher` timing | `test_evaluation.py` (percentiles) | `results/latency_raw.csv`, `summary.md` |
| 6 | ANN vs exact, recommended setting | `evaluation.run_ann_vs_enn` | `test_evaluation.py` | `results/ann_vs_enn_*.csv` |
| 7 | Wrong key -> 401 | `api.caller_tenant` | `test_api.py` | `acceptance` AC7 |

### How the numbers are measured (so they can be trusted)

* **Recall@5** = (labelled relevant documents found in the top 5) / (labelled relevant documents), averaged over the 16 questions
  (macro average). Labels were written from the documents alone and frozen (`evaluation/LABELS_FROZEN.md`, fingerprint in
  `labels.sha256`). Company B has only 8 documents, so its score is easy; read the per-tenant lines.
* **Latency**: each of the 16 questions is searched `--repeats` (default 5) times after 3 discarded warm-up searches;
  repetition is the outer loop. *Embedding ms* = the Gemini request (retries included, and counted). *Database ms* = client-side
  time of the `$vectorSearch` aggregate, i.e. server work **plus** the network round trip to Atlas; an Atlas `ping` baseline is
  recorded next to it. *End-to-end* = the whole `Searcher.search` call (not including HTTP in front of the API). Percentiles use
  linear interpolation. Raw rows: `results/latency_raw.csv`.
* **ANN vs exact**: same 16 questions, same tenant and filters, same query vector, top 5. *overlap@5* = share of the exact top 5
  that ANN also returned; this is different from Recall@5, which is measured against human labels. With 38 documents even small
  `numCandidates` is expected to match exact search; the result shows nothing about large collections.

## Results files (created by the commands above)

`results/`: `ingest_log.jsonl`, `retrieval_raw.json`, `recall_at_5.csv`, `latency_raw.csv`, `ann_vs_enn_raw.csv`,
`ann_vs_enn_summary.csv`, `summary.json`, `summary.md`, `acceptance.json`. `deliverables/`: `MANAGER_NOTE.md`, `RISKS_AND_NEXT_STEPS.md`.

## Using the notebook instead

`jupyter lab` from this folder, open `Vector_Search_Assignment.ipynb`, run all cells (needs `.env`). Optional demos
(`RUN_SCALE_DEMO`, `RUN_MIGRATION_DEMO`) are off by default and not required by the ticket.

## Changing the embedding model or dimension

Never mix. Documents and queries must use the same model and dimension. A different dimension is rejected by Atlas, but a
different model with the same dimension returns confident wrong results with no error (notebook section 11 shows this).
`content_hash` includes model and dimension, so changing `EMBED_MODEL`/`EMBED_DIM` makes `ingest` re-embed every document;
do it into a **new** collection and index (change `COLLECTION_NAME` / `INDEX_NAME`), evaluate, then switch.

## Known limitations

* Only 38 documents and 16 questions: quality and ANN conclusions are not evidence about production scale.
* `department` / `country` allow-lists are constants in `config.py` (a test fails if the dataset drifts from them).
* Stored documents that disappear from `documents.json` are reported as `orphans_in_collection` but never deleted.
* API keys are a static environment mapping: no rotation, expiry or per-key audit.
* Live Atlas/Gemini behaviour is verified only by `python -m search101.acceptance` and `python -m search101.evaluation`;
  offline tests use fakes (`mongomock`, a stub embedding client).
