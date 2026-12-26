# results/

Generated evidence. Nothing here is hand-written. Created by:

| File | Created by |
|---|---|
| `ingest_log.jsonl` | `python -m search101.ingest` (one JSON line per run: inserted / unchanged / embedding_requests / counts) and `acceptance` |
| `retrieval_raw.json`, `recall_at_5.csv` | `python -m search101.evaluation` (retrieved IDs, titles, scores per question) |
| `latency_raw.csv` | `python -m search101.evaluation` (every sample: embed_ms, search_ms, total_ms) |
| `ann_vs_enn_raw.csv`, `ann_vs_enn_summary.csv` | `python -m search101.evaluation` |
| `summary.json`, `summary.md` | `python -m search101.evaluation` |
| `acceptance.json` | `python -m search101.acceptance` |

None of these files contain keys or connection strings.
