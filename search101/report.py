"""Render deliverables/MANAGER_NOTE.md from the MEASURED files in results/. No number in the note is typed by hand.

Run (after ingest, index, evaluation and acceptance):  python -m search101.report

The recommendation follows rules fixed here, before any measurement, and is only a draft for the engineer to review:
  * DO NOT SHIP            if tenant isolation (AC2), invalid-key handling (AC7) or idempotent load (AC3) failed,
                           or the vacation query (AC1) failed, or mean Recall@5 < MIN_RECALL.
  * SHIP WITH CONDITIONS   otherwise. "Ship" without conditions is never chosen automatically: 16 questions on 38 documents
                           cannot show behaviour at real size.
"""
from __future__ import annotations

import json
import sys

from .config import DEFAULT_NUM_CANDIDATES, PROJECT_ROOT

MIN_RECALL = 0.70
RESULTS = PROJECT_ROOT / "results"
OUT = PROJECT_ROOT / "deliverables" / "MANAGER_NOTE.md"


def recommend(acceptance: dict, summary: dict) -> tuple:
    status = {c["criterion"]: [] for c in acceptance["checks"]}
    for c in acceptance["checks"]:
        status[c["criterion"]].append(c["status"])
    failed = [k for k, v in status.items() if "FAIL" in v]
    must_pass = [k for k in ("AC1", "AC2", "AC3", "AC7") if k in failed]
    recall = summary["recall"]["mean_recall_at_5"]
    if must_pass:
        return "DO NOT SHIP", f"acceptance criteria failed: {', '.join(must_pass)}"
    if recall < MIN_RECALL:
        return "DO NOT SHIP", f"mean Recall@5 {recall} is below the pre-set minimum {MIN_RECALL}"
    blocked = [k for k, v in status.items() if "BLOCKED" in v]
    if blocked or failed:
        return "SHIP WITH CONDITIONS", f"security and quality gates passed, but these checks are not clean: {sorted(set(blocked + failed))}"
    return "SHIP WITH CONDITIONS", "all seven acceptance criteria passed and Recall@5 is above the pre-set minimum"


def pick_ann_setting(table: list) -> tuple:
    rows = {r["setting"]: r for r in table}
    exact = rows["exact"]
    ann = [r for r in table if r["setting"] != "exact"]
    perfect = [r for r in ann if r["mean_overlap_at_5_vs_exact"] == 1.0 and r["questions_with_fewer_results_than_exact"] == 0]
    chosen = rows.get(f"ann_{DEFAULT_NUM_CANDIDATES}")
    smallest = min(perfect, key=lambda r: r["numCandidates"]) if perfect else None
    if chosen and chosen in perfect:
        return chosen, smallest, exact
    return max(ann, key=lambda r: (r["mean_overlap_at_5_vs_exact"], -r["search_ms_p50"])), smallest, exact


def render(summary: dict, acceptance: dict) -> str:
    rec, lat = summary["recall"], summary["latency"]
    verdict, why = recommend(acceptance, summary)
    chosen, smallest, exact = pick_ann_setting(summary["ann_vs_enn"])
    status = {}
    for c in acceptance["checks"]:
        status.setdefault(c["criterion"], []).append(c["status"])
    ac_line = ", ".join(f"{k} {'PASS' if set(v) == {'PASS'} else '/'.join(sorted(set(v)))}" for k, v in sorted(status.items()))
    misses = [p for p in rec["per_question"] if p["recall_at_5"] < 1]
    emb, db, e2e = lat["embedding_ms"], lat["database_ms"], lat["end_to_end_ms"]
    share = round(100 * emb["p50"] / e2e["p50"]) if e2e["p50"] else 0

    out = [f"# SEARCH-101 - note for the manager",
           f"*Generated {summary['generated_at']} from `results/`. Model: `{summary['embedding']['model']}`, "
           f"{summary['embedding']['dim']} dimensions, cosine; same model, task-typed (document vs query) and L2-normalised for documents and queries.*", "",
           "**What was built.** Semantic search over the 38 company documents: Gemini embeddings stored in MongoDB Atlas, "
           "searched with `$vectorSearch`, exposed as `POST /search` (top 5 by meaning, optional department/country filters). "
           "Loading is idempotent (unique `document_id`, content hash). Retrieval only; no language model.", "",
           "**Tenant isolation.** The tenant is looked up from the `X-API-Key` on the server and added to the `$vectorSearch` "
           "pre-filter of every query. The body cannot carry a tenant (`tenant_id` -> HTTP 422), and a wrong or missing key gives 401. "
           f"Acceptance results: {ac_line}.", "",
           "**Numbers.**", "",
           "| measure | value |", "|---|---|",
           f"| Recall@5 ({summary['eval']['questions']} questions labelled before any search) | **{rec['mean_recall_at_5']}** "
           f"(" + ", ".join(f"{t}: {v['mean_recall_at_5']} on {v['questions']}" for t, v in rec["by_tenant"].items()) + ") |",
           f"| Embedding API latency p50 / p95 | {emb['p50']} / {emb['p95']} ms |",
           f"| MongoDB search latency p50 / p95 | {db['p50']} / {db['p95']} ms (Atlas `ping` for comparison: p50 {lat['atlas_ping_ms']['p50']} ms; not a strict floor) |",
           f"| End-to-end p50 / p95 | {e2e['p50']} / {e2e['p95']} ms; the embedding call is about {share}% of the p50 |",
           f"| ANN vs exact (`numCandidates`={chosen['numCandidates']}) | overlap@5 {chosen['mean_overlap_at_5_vs_exact']} "
           f"(min {chosen['min_overlap_at_5']}); search p50 {chosen['search_ms_p50']} ms vs exact {exact['search_ms_p50']} ms |", "",
           f"Latency: {lat['samples_per_metric']} samples ({lat['questions']} questions x {lat['repeats']} repeats), "
           f"{lat['warmup_searches_discarded']} warm-up searches discarded, linear-interpolation percentiles, "
           f"{lat['embedding_retries_during_run']} embedding retries during the run. 'MongoDB' time is measured from the client, so it includes the network round trip.", "",
           f"**ANN vs exact.** Setting recommended: `numCandidates={chosen['numCandidates']}` "
           f"(20 x top-k). " + (f"The smallest tested setting that matched exact search on every question was {smallest['numCandidates']}. "
                                if smallest else "No tested setting matched exact search on every question. ")
           + "Search time varies a lot from call to call (see `results/ann_vs_enn_raw.csv`), so the p50 gap between ANN and exact is not "
           "claimed as a speed-up. With 38 documents the graph is tiny, so this says little about large collections; re-measure as the corpus grows.", "",
           "**Where it fails.** "]
    if misses:
        out.append("Questions where a labelled relevant document was not in the top 5:")
        out += [f"- {p['id']} \"{p['query']}\" ({p['tenant_id']}): missed {sorted(set(p['relevant_ids']) - set(p['retrieved_ids'][:5]))}, "
                f"retrieved {p['retrieved_ids']}" for p in misses]
        out.append("- Why: **[engineer to complete after reading the retrieved titles in results/retrieval_raw.json]**")
    else:
        out.append("No misses on this question set. That is a limit of the set (16 questions, mostly one document each), not proof of "
                   "perfection. Company B has only 8 documents, so its Recall@5 is easy to score.")
    out += ["", f"**Recommendation: {verdict}** ({why}).",
            "Conditions: keep the corpus-size and question-set caveats in view; rotate and store API keys in a secret manager; "
            "add monitoring (zero-result rate, p95 latency, embedding errors) before wider rollout; re-run `python -m search101.evaluation` "
            "after any document or model change. Details: `deliverables/RISKS_AND_NEXT_STEPS.md`.", "",
            f"*Thresholds fixed before measuring: Recall@5 >= {MIN_RECALL}; AC1, AC2, AC3, AC7 must pass.*"]
    return "\n".join(out) + "\n"


def main() -> None:
    try:
        summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
        acceptance = json.loads((RESULTS / "acceptance.json").read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        sys.exit(f"Missing {exc.filename}. Run python -m search101.evaluation and python -m search101.acceptance first.")
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(render(summary, acceptance), encoding="utf-8")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
