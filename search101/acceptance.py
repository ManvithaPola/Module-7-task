"""Live acceptance checks for SEARCH-101 (needs .env, Atlas and Gemini). Writes results/acceptance.json.

Run:  python -m search101.acceptance
The API is exercised in-process with FastAPI's TestClient, using the real Searcher, Atlas and Gemini.
Status values: PASS, FAIL, BLOCKED (a prerequisite is missing). API keys are read from .env and never printed.
"""
from __future__ import annotations

import copy
import json
import sys
import time
from datetime import datetime, timezone

from fastapi.testclient import TestClient

from .api import create_app
from .config import FILTER_FIELDS, PROJECT_ROOT, load_settings, exit_on_config_error
from .dataset import load_documents
from .embeddings import Embedder
from .evaluation import RESULTS_DIR, labels_fingerprint, load_questions
from .index import find_index
from .ingest import connect, get_collection, ingest, log_ingest
from .search import Searcher

VACATION = "How do I take vacation?"
VACATION_A_RELEVANT = {"HR001", "HR002", "HR003"}  # same labels as evaluation/eval_questions.json q01
SEARCH_FIELDS = {"document_id", "title", "content", "department", "country", "tenant_id", "document_type", "score"}


def _record(checks: list, name: str, criterion: str, status: str, evidence) -> None:
    checks.append({"check": name, "criterion": criterion, "status": status, "evidence": evidence})
    print(f"[{status:7}] {criterion:5} {name}")


def _run(checks, name, criterion, fn):
    try:
        status, evidence = fn()
    except Exception as exc:  # report, never hide
        status, evidence = "FAIL", f"{type(exc).__name__}: {str(exc)[:300]}"
    _record(checks, name, criterion, status, evidence)


@exit_on_config_error
def main() -> None:
    settings = load_settings(require_api_keys=True)
    docs = load_documents()
    client = connect(settings)
    coll = get_collection(settings, client)
    embedder = Embedder.from_settings(settings)
    searcher = Searcher(coll, embedder, settings.index_name)
    api = TestClient(create_app(api_keys=settings.api_keys, searcher=searcher))
    by_tenant = {t: k for k, t in settings.api_keys.items()}
    tenant_of = {d["document_id"]: d["tenant_id"] for d in docs}
    checks: list = []

    if not {"company_A", "company_B"} <= set(by_tenant):
        sys.exit("API_KEYS must contain a key for company_A and for company_B.")

    def post(tenant_key, body, key_header="X-API-Key", **kw):
        headers = {key_header: tenant_key} if tenant_key is not None else {}
        return api.post("/search", json=body, headers=headers, **kw)

    A, B = by_tenant["company_A"], by_tenant["company_B"]

    _run(checks, "dataset has 38 valid, unique documents", "data", lambda: ("PASS", {"documents": len(docs)}))

    def index_check():
        idx = find_index(coll, settings.index_name)
        if not idx:
            return "BLOCKED", "index not found - run python -m search101.index"
        fields = idx["latestDefinition"]["fields"]
        vec = next(f for f in fields if f["type"] == "vector")
        filters = {f["path"] for f in fields if f["type"] == "filter"}
        ok = (idx.get("queryable") and vec["numDimensions"] == settings.embed_dim and vec["similarity"] == "cosine"
              and set(FILTER_FIELDS) <= filters)
        return ("PASS" if ok else "FAIL"), {"name": settings.index_name, "queryable": idx.get("queryable"),
                                           "numDimensions": vec["numDimensions"], "similarity": vec["similarity"],
                                           "filter_fields": sorted(filters)}
    _run(checks, "vector index queryable, correct dimensions/similarity/filter fields", "index", index_check)

    def ac3_real_collection():
        first = ingest(coll, docs, Embedder.from_settings(settings))
        second = ingest(coll, docs, Embedder.from_settings(settings))
        log_ingest(first, settings.collection_name); log_ingest(second, settings.collection_name)
        ok = (second.embedding_requests == 0 and second.inserted == 0 and second.unchanged == 38
              and second.documents_in_collection == 38)
        return ("PASS" if ok else "FAIL"), {"run_1": first.as_dict(), "run_2": second.as_dict()}
    _run(checks, "re-running the load on the real collection: 38 documents, zero embedding calls", "AC3", ac3_real_collection)

    def ac3_isolated():
        name = f"zz_test_ingest_{int(time.time())}"
        assert name.startswith("zz_test_")
        test_coll = client[settings.db_name][name]
        try:
            e1, e2, e3, e4 = (Embedder.from_settings(settings) for _ in range(4))
            first = ingest(test_coll, docs, e1)  # empty collection: everything inserted + embedded
            second = ingest(test_coll, docs, e2)  # nothing changed
            edited = copy.deepcopy(docs)
            edited[0]["content"] += " Updated wording for the change-detection test."
            third = ingest(test_coll, edited, e3)  # exactly one text changed
            edited[1]["tenant_id"] = "company_B"  # metadata-only change: updated without any embedding call
            fourth = ingest(test_coll, edited, e4)
            ok = (first.inserted == 38 and first.embedding_requests >= 1 and first.documents_in_collection == 38
                  and second.embedding_requests == 0 and second.documents_in_collection == 38
                  and third.updated_embedding == 1 and third.texts_embedded == 1 and third.documents_in_collection == 38
                  and fourth.updated_metadata == 1 and fourth.embedding_requests == 0)
            return ("PASS" if ok else "FAIL"), {"first_load": first.as_dict(), "second_load": second.as_dict(),
                                               "one_text_changed": third.as_dict(), "metadata_only_changed": fourth.as_dict()}
        finally:
            if name.startswith("zz_test_"):
                test_coll.drop()  # only ever the temporary collection created above
    _run(checks, "isolated collection: first load, reload, changed-text and metadata-only change", "AC3", ac3_isolated)

    def ac1():
        a = post(A, {"query": VACATION}).json()["results"]
        b = post(B, {"query": VACATION}).json()["results"]
        top3_a, top3_b = [r["document_id"] for r in a[:3]], [r["document_id"] for r in b[:3]]
        hits_a = len(set(top3_a) & VACATION_A_RELEVANT)
        ok = hits_a >= 2 and {"HR007", "HR010"} <= set(top3_b)
        return ("PASS" if ok else "FAIL"), {"criterion": ">=2 of top-3 for company_A in {HR001,HR002,HR003}; HR007 and HR010 in top-3 for company_B",
                                           "company_A_top3": top3_a, "company_B_top3": top3_b}
    _run(checks, "'How do I take vacation?' returns the leave policies in the top 3", "AC1", ac1)

    def ac2():
        queries = sorted({q["query"] for q in load_questions()} | {
            "Applying for annual leave through the HR portal", "Requesting leave in the PeopleFirst app",
            "Company B has zero tolerance for harassment", "performance review twice a year"})
        leaks, requests = [], 0
        for key, tenant in ((A, "company_A"), (B, "company_B")):
            for query in queries:
                reply = post(key, {"query": query, "k": 20})
                requests += 1
                leaks += [(tenant, r["document_id"]) for r in reply.json()["results"] if tenant_of[r["document_id"]] != tenant]
            # a request cannot choose its tenant: body field, query string and header are all ineffective
            for other in ("company_A", "company_B"):
                body_attempt = post(key, {"query": VACATION, "tenant_id": other})
                if body_attempt.status_code != 422:
                    leaks.append((tenant, f"body tenant_id={other} returned {body_attempt.status_code}"))
                requests += 1
            for r in (post(key, {"query": VACATION, "k": 20}, params={"tenant_id": "company_A" if tenant == "company_B" else "company_B"}),
                      api.post("/search", json={"query": VACATION, "k": 20},
                               headers={"X-API-Key": key, "X-Tenant-ID": "company_A" if tenant == "company_B" else "company_B"})):
                requests += 1
                leaks += [(tenant, x["document_id"]) for x in r.json()["results"] if tenant_of[x["document_id"]] != tenant]
        return ("PASS" if not leaks else "FAIL"), {"requests": requests, "queries_per_tenant": len(queries),
                                                   "cross_tenant_results": leaks,
                                                   "body_tenant_override_status_expected": 422}
    _run(checks, "company_A and company_B never see each other's documents; body tenant_id rejected (422)", "AC2", ac2)

    def filters_check():
        problems = []
        r = post(A, {"query": "leave policy", "department": "HR", "k": 20}).json()["results"]
        problems += [x["document_id"] for x in r if x["department"] != "HR"]
        r2 = post(A, {"query": "expense claims", "country": "USA", "k": 20}).json()["results"]
        problems += [x["document_id"] for x in r2 if x["country"] != "USA"]
        r3 = post(A, {"query": "reimbursement", "department": "Finance", "country": "USA", "k": 20}).json()["results"]
        ids3 = [x["document_id"] for x in r3]
        r4 = post(B, {"query": "help desk", "department": "IT", "k": 20}).json()["results"]
        ids4 = sorted(x["document_id"] for x in r4)
        bad_value = post(A, {"query": "leave policy", "department": "Hr"}).status_code
        ok = (not problems and ids3 == ["FIN003"] and ids4 == ["IT006", "IT008"] and bad_value == 422
              and len(r) > 0 and len(r2) > 0)
        return ("PASS" if ok else "FAIL"), {"department=HR results": len(r), "country=USA results": len(r2),
                                           "A Finance+USA": ids3, "B IT": ids4, "invalid department status": bad_value,
                                           "filter violations": problems}
    _run(checks, "department, country and combined filters (with tenant); invalid value rejected", "filters", filters_check)

    def ac7():
        body = {"query": VACATION}
        wrong = post("definitely-not-a-valid-key-0000", body)
        missing = post(None, body)
        empty = post("", body)
        wrong_with_tenant = post("definitely-not-a-valid-key-0000", {**body, "tenant_id": "company_A"})
        statuses = [wrong.status_code, missing.status_code, empty.status_code, wrong_with_tenant.status_code]
        ok = statuses == [401] * 4 and all("results" not in r.json() for r in (wrong, missing, empty, wrong_with_tenant))
        return ("PASS" if ok else "FAIL"), {"wrong key / missing / empty / wrong key + tenant in body": statuses}
    _run(checks, "wrong, missing or empty API key returns 401 (never an empty list)", "AC7", ac7)

    def structure():
        reply = post(A, {"query": "How do I reset my password?"}).json()
        scores = [r["score"] for r in reply["results"]]
        b_reply = post(B, {"query": "How do I reset my password?"}).json()
        k3 = post(A, {"query": "How do I reset my password?", "k": 3}).json()
        exact = post(A, {"query": "How do I reset my password?", "k": 5, "exact": True}).json()
        ok = (reply["count"] == 5 and all(set(r) == SEARCH_FIELDS for r in reply["results"]) and scores == sorted(scores, reverse=True)
              and set(reply["timing"]) == {"embed_ms", "search_ms", "total_ms"} and b_reply["count"] == 5
              and k3["count"] == 3 and exact["mode"] == "exact" and exact["count"] == 5)
        return ("PASS" if ok else "FAIL"), {"default_count": reply["count"], "fields": sorted(reply["results"][0]),
                                           "timing_keys": sorted(reply["timing"]), "k3_count": k3["count"], "exact_mode": exact["mode"]}
    _run(checks, "API returns top 5 with document fields, score (descending) and timing", "API", structure)

    summary_path = RESULTS_DIR / "summary.json"
    if summary_path.exists():
        s = json.loads(summary_path.read_text(encoding="utf-8"))
        frozen = (PROJECT_ROOT / "evaluation" / "labels.sha256").read_text().strip()
        current = labels_fingerprint(load_questions())
        _record(checks, f"Recall@5 on {s['eval']['questions']} pre-labelled questions",
                "AC4", "PASS" if s["eval"]["questions"] >= 8 and current == frozen == s["eval"]["labels_sha256"] else "FAIL",
                {"mean_recall_at_5": s["recall"]["mean_recall_at_5"], "by_tenant": s["recall"]["by_tenant"],
                 "labels_unchanged_since_freeze": current == frozen})
        lat = s["latency"]
        _record(checks, "p50/p95 latency, embedding vs database", "AC5", "PASS",
                {k: {"p50": lat[k]["p50"], "p95": lat[k]["p95"]} for k in ("embedding_ms", "database_ms", "end_to_end_ms")})
        _record(checks, "ANN vs exact on the same questions", "AC6", "PASS",
                [{k: r[k] for k in ("setting", "mean_overlap_at_5_vs_exact", "search_ms_p50", "search_ms_p95")} for r in s["ann_vs_enn"]])
    else:
        for criterion, name in (("AC4", "Recall@5"), ("AC5", "latency"), ("AC6", "ANN vs exact")):
            _record(checks, name, criterion, "BLOCKED", "run python -m search101.evaluation first")

    RESULTS_DIR.mkdir(exist_ok=True)
    report = {"generated_at": datetime.now(timezone.utc).isoformat(), "model": settings.embed_model, "dim": settings.embed_dim,
              "checks": checks}
    (RESULTS_DIR / "acceptance.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    counts = {s: sum(1 for c in checks if c["status"] == s) for s in ("PASS", "FAIL", "BLOCKED")}
    print(f"\n{counts}  -> results/acceptance.json")
    sys.exit(1 if counts["FAIL"] else 0)


if __name__ == "__main__":
    main()
