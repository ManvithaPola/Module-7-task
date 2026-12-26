import pytest

from search101.config import DEFAULT_NUM_CANDIDATES
from search101.search import Searcher, TenantLeakError, build_filter, build_pipeline


class CapturingCollection:
    def __init__(self, docs=None):
        self.docs = docs or []
        self.pipelines = []

    def aggregate(self, pipeline):
        self.pipelines.append(pipeline)
        return iter([dict(d) for d in self.docs])


def hit(doc_id="HR001", tenant="company_A", score=0.9):
    return {"document_id": doc_id, "title": "t", "content": "c", "department": "HR", "country": "India",
            "tenant_id": tenant, "document_type": "policy", "score": score}


def stage_of(pipeline):
    assert list(pipeline[0]) == ["$vectorSearch"], "$vectorSearch must be the first stage"
    return pipeline[0]["$vectorSearch"]


def test_build_filter_shape_and_validation():
    assert build_filter({"tenant_id": "company_A", "department": "HR"}) == {
        "$and": [{"tenant_id": {"$eq": "company_A"}}, {"department": {"$eq": "HR"}}]}
    for bad in ({}, {"salary": "x"}, {"department": ""}, {"department": 5}):
        with pytest.raises(ValueError):
            build_filter(bad)


@pytest.mark.parametrize("kwargs", [
    {}, {"department": "HR"}, {"country": "USA"}, {"department": "Finance", "country": "USA"},
    {"exact": True}, {"exact": True, "department": "IT"}, {"num_candidates": 10}, {"k": 20},
])
def test_every_pipeline_has_the_tenant_filter_inside_vector_search(kwargs):
    pipeline = build_pipeline(index_name="idx", query_vector=[0.1], tenant_id="company_B", **kwargs)
    clauses = stage_of(pipeline)["filter"]["$and"]
    assert {"tenant_id": {"$eq": "company_B"}} in clauses
    assert all(list(c)[0] in ("tenant_id", "department", "country") for c in clauses)
    assert all(s.get("$match") is None for s in pipeline)  # no post-search filtering used for security


def test_ann_and_exact_stage_settings():
    ann = stage_of(build_pipeline(index_name="idx", query_vector=[0.1], tenant_id="t"))
    assert ann["numCandidates"] == DEFAULT_NUM_CANDIDATES and "exact" not in ann and ann["limit"] == 5
    assert ann["index"] == "idx" and ann["path"] == "embedding"
    exact = stage_of(build_pipeline(index_name="idx", query_vector=[0.1], tenant_id="t", exact=True))
    assert exact["exact"] is True and "numCandidates" not in exact


def test_tenant_is_mandatory():
    for tenant in (None, ""):
        with pytest.raises(ValueError):
            build_pipeline(index_name="idx", query_vector=[0.1], tenant_id=tenant)


@pytest.mark.parametrize("bad", [{"k": 0}, {"k": 21}, {"k": True}, {"num_candidates": 4}, {"num_candidates": 10_001},
                                 {"department": "hr"}, {"country": "Mars"}])
def test_invalid_parameters_rejected(bad):
    with pytest.raises(ValueError):
        build_pipeline(index_name="idx", query_vector=[0.1], tenant_id="t", **bad)


def test_search_embeds_query_projects_fields_and_reports_timing(embedder):
    coll = CapturingCollection([hit("HR001", score=0.91234567), hit("HR002", score=0.8)])
    response = Searcher(coll, embedder, "idx").search("  How do I take vacation?  ", tenant_id="company_A")
    assert [r["document_id"] for r in response.results] == ["HR001", "HR002"]
    assert response.results[0]["score"] == 0.912346
    assert set(response.timing) == {"embed_ms", "search_ms", "total_ms"}
    assert response.timing["total_ms"] >= response.timing["embed_ms"]
    stage = stage_of(coll.pipelines[0])
    assert len(stage["queryVector"]) == 768
    assert coll.pipelines[0][1]["$project"]["score"] == {"$meta": "vectorSearchScore"}
    assert "embedding" not in coll.pipelines[0][1]["$project"]


def test_reused_query_vector_skips_embedding(embedder, fake_client):
    coll = CapturingCollection([hit()])
    response = Searcher(coll, embedder, "idx").search("anything", tenant_id="company_A", query_vector=[0.5] * 768)
    assert fake_client.requests == [] and response.timing["embed_ms"] == 0.0


def test_cross_tenant_result_from_database_is_withheld(embedder):
    coll = CapturingCollection([hit("HR001", "company_A"), hit("HR007", "company_B")])
    with pytest.raises(TenantLeakError):
        Searcher(coll, embedder, "idx").search("vacation", tenant_id="company_A")


@pytest.mark.parametrize("query", ["", "  ", "ab", "x" * 501, None])
def test_invalid_queries_rejected(embedder, query):
    with pytest.raises(ValueError):
        Searcher(CapturingCollection(), embedder, "idx").search(query, tenant_id="company_A")


def test_empty_result_is_returned_as_empty_list(embedder):
    response = Searcher(CapturingCollection([]), embedder, "idx").search("vacation", tenant_id="company_A")
    assert response.results == []


def test_search_signature_has_no_generic_filters_argument_that_could_carry_a_tenant(embedder):
    with pytest.raises(TypeError):
        Searcher(CapturingCollection(), embedder, "idx").search("vacation", tenant_id="company_A",
                                                                filters={"tenant_id": "company_B"})
