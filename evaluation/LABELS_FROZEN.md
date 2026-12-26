# Evaluation labels - frozen before any retrieval

* `eval_questions.json` holds 16 questions: 10 for company_A and 6 for company_B. Five questions are asked once per tenant
  with identical wording (q01-q10); the other six are paraphrases with little word overlap (q11-q16), and q15 also uses
  department + country filters.
  Each has a tenant, optional filters, the relevant document IDs and a one-line reason.
* Labels were written by reading `documents.json` only. **No search had been run when they were written** (the code to run one
  did not exist yet). They are checked against dataset metadata only (known ID, same tenant, filters satisfied).
* Fingerprint (SHA-256 of the canonical JSON): see `labels.sha256`. `python -m search101.evaluation` prints it and stores it in
  `results/summary.json`; `python -m search101.acceptance` fails AC4 if the labels no longer match this fingerprint.
* If a label is ever corrected after seeing results, do not just edit the file: add a dated entry below with the reason, then
  update `labels.sha256`, and report both the old and the new Recall@5.

## Label corrections

None.
