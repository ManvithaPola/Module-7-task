import pytest

from search101.config import PROJECT_ROOT
from search101.evaluation import (QUESTIONS_PATH, first_relevant_rank, labels_fingerprint, load_questions, overlap_at_k,
                                  percentile, recall_at_k, run_ann_vs_enn, summarise_ms)
from search101.search import SearchResponse


def test_recall_at_k_examples():
    assert recall_at_k(["a", "b", "c", "d", "e"], ["a", "c", "z"]) == pytest.approx(2 / 3)
    assert recall_at_k(["x", "y", "z", "q", "w", "a"], ["a"]) == 0.0  # relevant doc at rank 6 is outside top 5
    assert recall_at_k(["a"], ["a"]) == 1.0
    assert recall_at_k([], ["a"]) == 0.0
    with pytest.raises(ValueError):
        recall_at_k(["a"], [])


def test_first_relevant_rank():
    assert first_relevant_rank(["x", "a", "b"], ["b", "a"]) == 2
    assert first_relevant_rank(["x"], ["a"]) is None


def test_overlap_at_k_compares_with_exact_list():
    assert overlap_at_k(["a", "b", "c", "d", "e"], ["e", "d", "c", "b", "a"]) == 1.0  # order does not matter
    assert overlap_at_k(["a", "b", "x", "y", "z"], ["a", "b", "c", "d", "e"]) == pytest.approx(0.4)
    assert overlap_at_k(["a"], ["a"]) == 1.0  # exact list shorter than k (small filtered scope)
    assert overlap_at_k(["a"], []) is None


def test_percentile_uses_linear_interpolation():
    values = list(range(1, 101))
    assert percentile(values, 50) == pytest.approx(50.5)
    assert percentile(values, 95) == pytest.approx(95.05)
    assert percentile([7], 95) == 7
    assert percentile([3, 1, 2], 50) == 2
    stats = summarise_ms([10, 20, 30, 40])
    assert stats["n"] == 4 and stats["p50"] == 25 and stats["max"] == 40


def test_eval_set_has_at_least_8_questions_and_valid_labels(docs):
    questions = load_questions(docs=docs)  # raises if a label is unknown, cross-tenant or breaks the filters
    assert len(questions) >= 8
    assert {q["tenant_id"] for q in questions} == {"company_A", "company_B"}
    assert len({q["id"] for q in questions}) == len(questions)
    assert all(q["relevant_ids"] for q in questions)
    assert any(q["filters"] for q in questions)


def test_labels_match_the_frozen_fingerprint():
    frozen = (PROJECT_ROOT / "evaluation" / "labels.sha256").read_text().strip()
    assert labels_fingerprint(load_questions(QUESTIONS_PATH)) == frozen, (
        "labels changed after they were frozen - document the reason in evaluation/LABELS_FROZEN.md")


class ScriptedSearcher:
    """ANN returns a wrong list for the smallest numCandidates; exact and larger settings agree."""

    class _Embedder:
        def embed_query(self, q):
            return [0.0]

    embedder = _Embedder()

    def search(self, query, *, tenant_id, department=None, country=None, k=5, exact=False, num_candidates=None, query_vector=None):
        ids = ["x1", "x2", "x3", "x4", "x5"] if (not exact and num_candidates == 5) else ["a", "b", "c", "d", "e"]
        results = [{"document_id": i} for i in ids]
        return SearchResponse(results=results, timing={"embed_ms": 0.0, "search_ms": 1.0 if exact else 0.5, "total_ms": 1.0},
                              mode="exact" if exact else "ann", k=k)


def test_ann_vs_enn_summary_calculation():
    questions = [{"id": "q1", "query": "query one", "tenant_id": "t", "filters": {}, "relevant_ids": ["a"]},
                 {"id": "q2", "query": "query two", "tenant_id": "t", "filters": {}, "relevant_ids": ["a", "z"]}]
    table, raw = run_ann_vs_enn(ScriptedSearcher(), questions, repeats=2)
    rows = {r["setting"]: r for r in table}
    assert rows["exact"]["mean_overlap_at_5_vs_exact"] == 1.0
    assert rows["ann_5"]["mean_overlap_at_5_vs_exact"] == 0.0 and rows["ann_5"]["questions_with_overlap_below_1"] == 2
    assert rows["ann_100"]["mean_overlap_at_5_vs_exact"] == 1.0
    assert rows["exact"]["mean_human_recall_at_5"] == pytest.approx(0.75)  # q1 -> 1.0, q2 -> 0.5
    assert rows["ann_5"]["mean_human_recall_at_5"] == 0.0
    assert rows["exact"]["samples"] == 4 and len(raw) == 2 * 2 * 5
