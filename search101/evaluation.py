"""Evaluation: Recall@5, p50/p95 latency (embedding vs database), ANN vs exact search.

Run:  python -m search101.evaluation [--repeats 5] [--warmup 3]
Outputs (results/): retrieval_raw.json, recall_at_5.csv, latency_raw.csv, ann_vs_enn_raw.csv, ann_vs_enn_summary.csv,
summary.json, summary.md.   Labels come from evaluation/eval_questions.json and are never edited by this code.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

from .config import DEFAULT_NUM_CANDIDATES, DEFAULT_TOP_K, PROJECT_ROOT, load_settings, exit_on_config_error
from .dataset import load_documents
from .embeddings import Embedder
from .index import find_index
from .ingest import get_collection
from .search import Searcher

QUESTIONS_PATH = PROJECT_ROOT / "evaluation" / "eval_questions.json"
RESULTS_DIR = PROJECT_ROOT / "results"
SWEEP = [5, 10, 50, 100]  # numCandidates values from the starter notebook


# ---------- pure metric helpers (unit-tested) ----------
def recall_at_k(retrieved: list, relevant: list, k: int = 5) -> float:
    """Share of the labelled relevant documents found in the first k results. Denominator = number of labelled relevant docs."""
    relevant_set = set(relevant)
    if not relevant_set:
        raise ValueError("a question needs at least one relevant document")
    return len(relevant_set & set(retrieved[:k])) / len(relevant_set)


def first_relevant_rank(retrieved: list, relevant: list):
    return next((i for i, doc_id in enumerate(retrieved, start=1) if doc_id in set(relevant)), None)


def overlap_at_k(approx: list, exact: list, k: int = 5):
    """ANN-vs-exact agreement: share of the exact top-k that ANN also returned. None if exact returned nothing."""
    exact_k = exact[:k]
    return None if not exact_k else len(set(approx[:k]) & set(exact_k)) / len(exact_k)


def percentile(values, p: float) -> float:
    """Linear-interpolation percentile (same method as numpy's default)."""
    xs = sorted(values)
    if not xs:
        raise ValueError("no values")
    pos = (len(xs) - 1) * p / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def summarise_ms(values) -> dict:
    values = list(values)
    return {"n": len(values), "p50": round(percentile(values, 50), 2), "p95": round(percentile(values, 95), 2),
            "mean": round(statistics.mean(values), 2), "min": round(min(values), 2), "max": round(max(values), 2)}


def labels_fingerprint(questions: list) -> str:
    canonical = json.dumps(questions, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_questions(path: Path = QUESTIONS_PATH, docs: list | None = None) -> list:
    with open(path, encoding="utf-8") as handle:
        questions = json.load(handle)
    if docs is not None:  # sanity-check the labels against the dataset metadata (not against search results)
        by_id = {d["document_id"]: d for d in docs}
        for q in questions:
            for rid in q["relevant_ids"]:
                doc = by_id.get(rid)
                if doc is None or doc["tenant_id"] != q["tenant_id"] or any(doc[k] != v for k, v in q["filters"].items()):
                    raise ValueError(f"{q['id']}: label {rid} is unknown, belongs to another tenant, or breaks the filters")
    return questions


def _search_args(q: dict) -> dict:
    return {"tenant_id": q["tenant_id"], "department": q["filters"].get("department"), "country": q["filters"].get("country")}


def _write_csv(path: Path, rows: list) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# ---------- the three experiments ----------
def run_recall(searcher: Searcher, questions: list, k: int = DEFAULT_TOP_K) -> dict:
    per_question = []
    for q in questions:
        response = searcher.search(q["query"], k=k, **_search_args(q))
        ids = [r["document_id"] for r in response.results]
        per_question.append({
            "id": q["id"], "query": q["query"], "tenant_id": q["tenant_id"], "filters": q["filters"],
            "relevant_ids": q["relevant_ids"], "retrieved_ids": ids,
            "retrieved_titles": [r["title"] for r in response.results],
            "scores": [r["score"] for r in response.results],
            "recall_at_5": round(recall_at_k(ids, q["relevant_ids"], k), 4),
            "first_relevant_rank": first_relevant_rank(ids, q["relevant_ids"]),
            "top3_relevant": len(set(ids[:3]) & set(q["relevant_ids"])),
        })
    by_tenant = {}
    for tenant in sorted({q["tenant_id"] for q in questions}):
        rows = [p["recall_at_5"] for p in per_question if p["tenant_id"] == tenant]
        by_tenant[tenant] = {"questions": len(rows), "mean_recall_at_5": round(statistics.mean(rows), 4)}
    return {"k": k, "num_candidates": DEFAULT_NUM_CANDIDATES, "mode": "ann",
            "mean_recall_at_5": round(statistics.mean(p["recall_at_5"] for p in per_question), 4),
            "by_tenant": by_tenant, "per_question": per_question}


def run_latency(searcher: Searcher, questions: list, repeats: int, warmup: int) -> tuple:
    for q in questions[:warmup]:  # warm-up: connection pool, TLS, index caches. Discarded.
        searcher.search(q["query"], **_search_args(q))
    retries_before = searcher.embedder.stats.retries
    rows = []
    for rep in range(1, repeats + 1):  # repetition is the OUTER loop so cache effects are spread across questions
        for q in questions:
            t = searcher.search(q["query"], **_search_args(q)).timing
            rows.append({"question_id": q["id"], "repeat": rep, **t})
    client = searcher.collection.database.client
    ping = []
    for _ in range(20):
        t0 = time.perf_counter()
        client.admin.command("ping")
        ping.append((time.perf_counter() - t0) * 1000)
    summary = {
        "questions": len(questions), "repeats": repeats, "warmup_searches_discarded": min(warmup, len(questions)),
        "samples_per_metric": len(rows), "percentile_method": "linear interpolation",
        "embedding_retries_during_run": searcher.embedder.stats.retries - retries_before,
        "embedding_ms": summarise_ms(r["embed_ms"] for r in rows),
        "database_ms": summarise_ms(r["search_ms"] for r in rows),
        "end_to_end_ms": summarise_ms(r["total_ms"] for r in rows),
        "atlas_ping_ms": summarise_ms(ping),
    }
    return summary, rows


def run_ann_vs_enn(searcher: Searcher, questions: list, repeats: int, k: int = DEFAULT_TOP_K) -> tuple:
    settings = [("exact", None)] + [(f"ann_{nc}", nc) for nc in SWEEP]
    raw, per_setting = [], {name: {"overlaps": [], "recalls": [], "short": 0, "unstable": 0, "ms": []} for name, _ in settings}
    for q in questions:
        vector = searcher.embedder.embed_query(q["query"])  # one query vector shared by every setting
        exact_ids = None
        for name, nc in settings:
            runs = []
            for rep in range(1, repeats + 1):
                r = searcher.search(q["query"], k=k, exact=nc is None, num_candidates=nc, query_vector=vector, **_search_args(q))
                runs.append([d["document_id"] for d in r.results])
                raw.append({"question_id": q["id"], "setting": name, "repeat": rep, "search_ms": r.timing["search_ms"],
                            "retrieved_ids": " ".join(runs[-1])})
                per_setting[name]["ms"].append(r.timing["search_ms"])
            ids = runs[0]
            if name == "exact":
                exact_ids = ids
            stats = per_setting[name]
            stats["unstable"] += int(any(r != ids for r in runs))
            stats["short"] += int(len(ids) < len(exact_ids))
            overlap = overlap_at_k(ids, exact_ids, k)
            if overlap is not None:
                stats["overlaps"].append(overlap)
            stats["recalls"].append(recall_at_k(ids, q["relevant_ids"], k))
    table = []
    for name, nc in settings:
        s = per_setting[name]
        table.append({
            "setting": name, "numCandidates": nc if nc is not None else "-",
            "mean_overlap_at_5_vs_exact": round(statistics.mean(s["overlaps"]), 4),
            "min_overlap_at_5": round(min(s["overlaps"]), 4),
            "questions_with_overlap_below_1": sum(1 for o in s["overlaps"] if o < 1),
            "questions_with_fewer_results_than_exact": s["short"],
            "questions_with_unstable_results": s["unstable"],
            "mean_human_recall_at_5": round(statistics.mean(s["recalls"]), 4),
            "search_ms_p50": round(percentile(s["ms"], 50), 2), "search_ms_p95": round(percentile(s["ms"], 95), 2),
            "samples": len(s["ms"]),
        })
    return table, raw


# ---------- orchestration ----------
def render_markdown(summary: dict) -> str:
    rec, lat = summary["recall"], summary["latency"]
    lines = [f"# Evaluation summary ({summary['generated_at']})", "",
             f"Embedding model `{summary['embedding']['model']}`, {summary['embedding']['dim']} dimensions "
             f"(documents: RETRIEVAL_DOCUMENT, queries: RETRIEVAL_QUERY, L2-normalised). Index similarity: cosine.",
             f"{summary['documents_in_collection']} documents, {summary['eval']['questions']} questions, "
             f"label fingerprint `{summary['eval']['labels_sha256'][:16]}...`", "",
             f"## Recall@5 (ANN, numCandidates={rec['num_candidates']})", "",
             f"Mean Recall@5 = **{rec['mean_recall_at_5']}** (macro average of per-question recall; "
             "recall = labelled relevant documents found in top 5 / labelled relevant documents)", ""]
    rows = ["| tenant | questions | mean Recall@5 |", "|---|---|---|"]
    rows += [f"| {t} | {v['questions']} | {v['mean_recall_at_5']} |" for t, v in rec["by_tenant"].items()]
    lines += rows + ["", "| id | tenant | recall@5 | first relevant rank | retrieved |", "|---|---|---|---|---|"]
    lines += [f"| {p['id']} | {p['tenant_id']} | {p['recall_at_5']} | {p['first_relevant_rank']} | {' '.join(p['retrieved_ids'])} |"
              for p in rec["per_question"]]
    lines += ["", f"## Latency (ms): {lat['samples_per_metric']} samples = {lat['questions']} questions x {lat['repeats']} repeats; "
              f"{lat['warmup_searches_discarded']} warm-up searches discarded; {lat['percentile_method']}", "",
              "| metric | p50 | p95 | mean | max |", "|---|---|---|---|---|"]
    for label, key in (("embedding API", "embedding_ms"), ("MongoDB $vectorSearch", "database_ms"),
                       ("end-to-end (service)", "end_to_end_ms"), ("Atlas ping (network floor)", "atlas_ping_ms")):
        v = lat[key]
        lines.append(f"| {label} | {v['p50']} | {v['p95']} | {v['mean']} | {v['max']} |")
    lines += ["", "## ANN vs exact (same questions, tenants, filters, k=5)", "",
              "| setting | mean overlap@5 | min overlap@5 | questions < 1 | short lists | human Recall@5 | search p50 | search p95 |",
              "|---|---|---|---|---|---|---|---|"]
    for r in summary["ann_vs_enn"]:
        lines.append(f"| {r['setting']} | {r['mean_overlap_at_5_vs_exact']} | {r['min_overlap_at_5']} | "
                     f"{r['questions_with_overlap_below_1']} | {r['questions_with_fewer_results_than_exact']} | "
                     f"{r['mean_human_recall_at_5']} | {r['search_ms_p50']} | {r['search_ms_p95']} |")
    return "\n".join(lines) + "\n"


@exit_on_config_error
def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args(argv)

    settings = load_settings()
    docs = load_documents()
    questions = load_questions(docs=docs)
    coll = get_collection(settings)
    stored = coll.count_documents({})
    idx = find_index(coll, settings.index_name)
    if stored != len(docs) or not idx or not idx.get("queryable"):
        sys.exit(f"Not ready: {stored}/{len(docs)} documents stored, index queryable={bool((idx or {}).get('queryable'))}. "
                 "Run: python -m search101.ingest   then   python -m search101.index")

    embedder = Embedder.from_settings(settings)
    searcher = Searcher(coll, embedder, settings.index_name)
    print(f"{len(questions)} questions, labels fingerprint {labels_fingerprint(questions)[:16]}...")

    print("1/3 Recall@5 ...")
    recall = run_recall(searcher, questions)
    print("2/3 latency ...")
    latency, latency_rows = run_latency(searcher, questions, args.repeats, args.warmup)
    print("3/3 ANN vs exact ...")
    ann_table, ann_raw = run_ann_vs_enn(searcher, questions, args.repeats)

    summary = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "environment": {"python": platform.python_version(), "pymongo": metadata.version("pymongo"),
                        "google-genai": metadata.version("google-genai")},
        "embedding": {"model": settings.embed_model, "dim": settings.embed_dim,
                      "document_task_type": "RETRIEVAL_DOCUMENT", "query_task_type": "RETRIEVAL_QUERY", "normalised": "L2"},
        "index": {"name": settings.index_name, "definition": idx.get("latestDefinition")},
        "collection": f"{settings.db_name}.{settings.collection_name}",
        "documents_in_collection": stored,
        "eval": {"questions": len(questions), "k": DEFAULT_TOP_K, "labels_sha256": labels_fingerprint(questions)},
        "recall": recall, "latency": latency, "ann_vs_enn": ann_table,
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "retrieval_raw.json").write_text(json.dumps(recall["per_question"], indent=2), encoding="utf-8")
    _write_csv(RESULTS_DIR / "recall_at_5.csv", [{k: (" ".join(v) if isinstance(v, list) else v) for k, v in p.items()
                                                  if k not in ("filters", "scores", "retrieved_titles")}
                                                 for p in recall["per_question"]])
    _write_csv(RESULTS_DIR / "latency_raw.csv", latency_rows)
    _write_csv(RESULTS_DIR / "ann_vs_enn_raw.csv", ann_raw)
    _write_csv(RESULTS_DIR / "ann_vs_enn_summary.csv", ann_table)
    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (RESULTS_DIR / "summary.md").write_text(render_markdown(summary), encoding="utf-8")
    print(render_markdown(summary))
    print(f"Raw data and summaries written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
