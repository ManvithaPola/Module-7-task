import pytest
from fastapi.testclient import TestClient

from search101.api import create_app
from search101.embeddings import EmbeddingError
from search101.search import SearchResponse
from tests.conftest import KEY_A, KEY_B

API_KEYS = {KEY_A: "company_A", KEY_B: "company_B"}


class StubSearcher:
    """Records what the API passes down; returns documents that belong to the tenant it was given."""

    def __init__(self, docs, error=None):
        self.docs, self.calls, self.error = docs, [], error

    def search(self, query, *, tenant_id, department=None, country=None, k=5, exact=False, **_):
        self.calls.append({"query": query, "tenant_id": tenant_id, "department": department, "country": country,
                           "k": k, "exact": exact})
        if self.error:
            raise self.error
        hits = [d for d in self.docs if d["tenant_id"] == tenant_id
                and (department is None or d["department"] == department)
                and (country is None or d["country"] == country)][:k]
        results = [{**{f: d[f] for f in ("document_id", "title", "content", "department", "country", "tenant_id",
                                          "document_type")}, "score": 0.9 - i / 100} for i, d in enumerate(hits)]
        return SearchResponse(results=results, timing={"embed_ms": 1.0, "search_ms": 2.0, "total_ms": 3.5},
                              mode="exact" if exact else "ann", k=k, num_candidates=None if exact else 100)


@pytest.fixture
def stub(docs):
    return StubSearcher(docs)


@pytest.fixture
def client(stub):
    return TestClient(create_app(api_keys=API_KEYS, searcher=stub))


def post(client, key, body):
    return client.post("/search", json=body, headers={"X-API-Key": key} if key is not None else {})


def test_top5_response_structure(client):
    reply = post(client, KEY_A, {"query": "How do I take vacation?"})
    assert reply.status_code == 200
    body = reply.json()
    assert body["count"] == 5 == len(body["results"]) and body["k"] == 5 and body["mode"] == "ann"
    assert set(body["results"][0]) == {"document_id", "title", "content", "department", "country", "tenant_id",
                                       "document_type", "score"}
    assert set(body["timing"]) == {"embed_ms", "search_ms", "total_ms"}


@pytest.mark.parametrize("key", ["wrong-key-wrong-key-wrong", "", None])
def test_wrong_empty_or_missing_key_returns_401_not_an_empty_list(client, stub, key):
    reply = post(client, key, {"query": "How do I take vacation?"})
    assert reply.status_code == 401
    assert "results" not in reply.json()
    assert stub.calls == []


def test_wrong_key_with_tenant_in_body_is_401_and_never_reaches_search(client, stub):
    reply = post(client, "wrong-key-wrong-key-wrong", {"query": "vacation?", "tenant_id": "company_A"})
    assert reply.status_code == 401 and stub.calls == []


@pytest.mark.parametrize("key,own", [(KEY_A, "company_A"), (KEY_B, "company_B")])
def test_each_company_only_gets_its_own_documents(client, key, own):
    results = post(client, key, {"query": "leave", "k": 20}).json()["results"]
    assert results and all(r["tenant_id"] == own for r in results)


@pytest.mark.parametrize("key,other", [(KEY_B, "company_A"), (KEY_A, "company_B")])
def test_tenant_in_body_is_rejected_with_422_and_never_used(client, stub, key, other):
    reply = post(client, key, {"query": "vacation?", "tenant_id": other})
    assert reply.status_code == 422 and stub.calls == []


@pytest.mark.parametrize("extra", ["tenant", "tenantId", "TENANT_ID", "filters"])
def test_any_unknown_body_field_is_rejected(client, extra):
    assert post(client, KEY_B, {"query": "vacation?", extra: "company_A"}).status_code == 422


def test_tenant_comes_from_key_even_with_query_string_or_header_attempts(client, stub):
    client.post("/search?tenant_id=company_A", json={"query": "vacation?"},
                headers={"X-API-Key": KEY_B, "X-Tenant-ID": "company_A", "Tenant-Id": "company_A"})
    assert stub.calls[-1]["tenant_id"] == "company_B"


def test_filters_are_passed_through_and_validated(client, stub):
    reply = post(client, KEY_A, {"query": "expense claims", "department": "Finance", "country": "USA"})
    assert reply.status_code == 200
    assert [r["document_id"] for r in reply.json()["results"]] == ["FIN003"]
    assert stub.calls[-1]["department"] == "Finance" and stub.calls[-1]["country"] == "USA"
    assert post(client, KEY_A, {"query": "expense claims", "department": "Hr"}).status_code == 422
    assert post(client, KEY_A, {"query": "expense claims", "country": "Mars"}).status_code == 422


@pytest.mark.parametrize("body", [{}, {"query": ""}, {"query": "ab"}, {"query": "   "}, {"query": "x" * 501},
                                  {"query": "valid query", "k": 0}, {"query": "valid query", "k": 21},
                                  {"query": "valid query", "k": "five"}, {"query": 123}])
def test_malformed_input_returns_422(client, body):
    assert post(client, KEY_A, body).status_code == 422


def test_k_default_and_bounds(client, stub):
    post(client, KEY_A, {"query": "valid query"})
    assert stub.calls[-1]["k"] == 5
    post(client, KEY_A, {"query": "valid query", "k": 20})
    assert stub.calls[-1]["k"] == 20


def test_exact_flag(client):
    assert post(client, KEY_A, {"query": "valid query", "exact": True}).json()["mode"] == "exact"


def test_upstream_failures_map_to_safe_errors(docs):
    reply = post(TestClient(create_app(api_keys=API_KEYS, searcher=StubSearcher(docs, EmbeddingError("secret detail")))),
                 KEY_A, {"query": "valid query"})
    assert reply.status_code == 502 and "secret detail" not in reply.text


def test_keys_are_never_echoed(client):
    reply = post(client, "wrong-key-wrong-key-wrong", {"query": "valid query"})
    assert KEY_A not in reply.text and KEY_B not in reply.text and "wrong-key-wrong-key-wrong" not in reply.text
