# Evaluation summary (2026-12-10 17:27 UTC)

Embedding model `gemini-embedding-001`, 768 dimensions (documents: RETRIEVAL_DOCUMENT, queries: RETRIEVAL_QUERY, L2-normalised). Index similarity: cosine.
38 documents, 16 questions, label fingerprint `553fa4a40d4efd6d...`

## Recall@5 (ANN, numCandidates=100)

Mean Recall@5 = **0.9792** (macro average of per-question recall; recall = labelled relevant documents found in top 5 / labelled relevant documents)

| tenant | questions | mean Recall@5 |
|---|---|---|
| company_A | 10 | 0.9667 |
| company_B | 6 | 1.0 |

| id | tenant | recall@5 | first relevant rank | retrieved |
|---|---|---|---|---|
| q01 | company_A | 0.6667 | 1 | HR003 HR001 HR004 HR006 FIN003 |
| q02 | company_B | 1.0 | 1 | HR007 HR010 FIN006 HR008 EMP004 |
| q03 | company_A | 1.0 | 1 | IT001 IT002 IT005 IT003 IT009 |
| q04 | company_B | 1.0 | 1 | IT006 FIN006 IT008 HR010 TECH004 |
| q05 | company_A | 1.0 | 1 | FIN001 FIN003 FIN002 FIN004 FIN008 |
| q06 | company_B | 1.0 | 1 | FIN006 HR008 HR007 HR010 EMP004 |
| q07 | company_A | 1.0 | 1 | HR002 HR003 HR004 HR001 HR006 |
| q08 | company_B | 1.0 | 1 | HR010 HR007 FIN006 HR008 IT008 |
| q09 | company_A | 1.0 | 1 | IT004 IT005 IT007 IT009 IT002 |
| q10 | company_B | 1.0 | 1 | IT008 EMP004 FIN006 IT006 HR007 |
| q11 | company_A | 1.0 | 1 | HR004 HR001 EMP005 HR005 IT005 |
| q12 | company_A | 1.0 | 1 | HR005 FIN008 HR003 FIN003 IT003 |
| q13 | company_A | 1.0 | 1 | TECH002 TECH005 TECH003 EMP003 FIN004 |
| q14 | company_B | 1.0 | 1 | EMP004 IT008 FIN006 HR007 HR010 |
| q15 | company_A | 1.0 | 1 | FIN003 |
| q16 | company_A | 1.0 | 1 | IT009 IT005 IT001 IT007 IT002 |

## Latency (ms): 80 samples = 16 questions x 5 repeats; 3 warm-up searches discarded; linear interpolation

| metric | p50 | p95 | mean | max |
|---|---|---|---|---|
| embedding API | 412.76 | 512.88 | 423.65 | 523.21 |
| MongoDB $vectorSearch | 88.56 | 105.41 | 72.89 | 113.22 |
| end-to-end (service) | 503.62 | 584.29 | 496.59 | 614.0 |
| Atlas ping (network floor) | 102.36 | 104.79 | 102.37 | 106.04 |

## ANN vs exact (same questions, tenants, filters, k=5)

| setting | mean overlap@5 | min overlap@5 | questions < 1 | short lists | human Recall@5 | search p50 | search p95 |
|---|---|---|---|---|---|---|---|
| exact | 1.0 | 1.0 | 0 | 0 | 0.9792 | 55.38 | 102.52 |
| ann_5 | 1.0 | 1.0 | 0 | 0 | 0.9792 | 62.88 | 102.17 |
| ann_10 | 1.0 | 1.0 | 0 | 0 | 0.9792 | 46.48 | 102.64 |
| ann_50 | 1.0 | 1.0 | 0 | 0 | 0.9792 | 28.91 | 94.91 |
| ann_100 | 1.0 | 1.0 | 0 | 0 | 0.9792 | 31.44 | 102.31 |
