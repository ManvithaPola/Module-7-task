"""Uses SYNTHETIC numbers to test the report logic only. These values are never written to results/."""
import copy

from search101.report import pick_ann_setting, recommend, render

LAT = {"n": 10, "p50": 100.0, "p95": 200.0, "mean": 110.0, "min": 80.0, "max": 250.0}
SUMMARY = {
    "generated_at": "TEST", "embedding": {"model": "m", "dim": 768},
    "eval": {"questions": 2},
    "recall": {"mean_recall_at_5": 0.9, "by_tenant": {"company_A": {"mean_recall_at_5": 1.0, "questions": 1}},
               "per_question": [{"id": "q1", "query": "x", "tenant_id": "company_A", "recall_at_5": 1.0, "relevant_ids": ["a"],
                                 "retrieved_ids": ["a"]},
                                {"id": "q2", "query": "y", "tenant_id": "company_A", "recall_at_5": 0.5, "relevant_ids": ["a", "b"],
                                 "retrieved_ids": ["a", "c"]}]},
    "latency": {"samples_per_metric": 10, "questions": 2, "repeats": 5, "warmup_searches_discarded": 2,
                "percentile_method": "linear interpolation", "embedding_retries_during_run": 0,
                "embedding_ms": {**LAT, "p50": 300.0}, "database_ms": LAT, "end_to_end_ms": {**LAT, "p50": 400.0},
                "atlas_ping_ms": LAT},
    "ann_vs_enn": [
        {"setting": "exact", "numCandidates": "-", "mean_overlap_at_5_vs_exact": 1.0, "min_overlap_at_5": 1.0,
         "questions_with_fewer_results_than_exact": 0, "search_ms_p50": 50.0},
        {"setting": "ann_5", "numCandidates": 5, "mean_overlap_at_5_vs_exact": 0.9, "min_overlap_at_5": 0.6,
         "questions_with_fewer_results_than_exact": 1, "search_ms_p50": 40.0},
        {"setting": "ann_100", "numCandidates": 100, "mean_overlap_at_5_vs_exact": 1.0, "min_overlap_at_5": 1.0,
         "questions_with_fewer_results_than_exact": 0, "search_ms_p50": 45.0}],
}


def acceptance(**overrides):
    statuses = {"AC1": "PASS", "AC2": "PASS", "AC3": "PASS", "AC4": "PASS", "AC5": "PASS", "AC6": "PASS", "AC7": "PASS"}
    statuses.update(overrides)
    return {"checks": [{"criterion": k, "status": v, "check": k, "evidence": {}} for k, v in statuses.items()]}


def test_recommendation_rules():
    assert recommend(acceptance(), SUMMARY)[0] == "SHIP WITH CONDITIONS"
    for ac in ("AC1", "AC2", "AC3", "AC7"):
        assert recommend(acceptance(**{ac: "FAIL"}), SUMMARY)[0] == "DO NOT SHIP"
    low = copy.deepcopy(SUMMARY)
    low["recall"]["mean_recall_at_5"] = 0.5
    assert recommend(acceptance(), low)[0] == "DO NOT SHIP"


def test_ann_setting_prefers_default_when_it_matches_exact():
    chosen, smallest, exact = pick_ann_setting(SUMMARY["ann_vs_enn"])
    assert chosen["numCandidates"] == 100 and smallest["numCandidates"] == 100 and exact["setting"] == "exact"


def test_render_contains_measured_values_and_lists_misses():
    text = render(SUMMARY, acceptance())
    assert "0.9" in text and "300.0 / 100.0" not in text and "300.0 / 200.0" in text
    assert "q2" in text and "['b']" in text
    assert "SHIP WITH CONDITIONS" in text
