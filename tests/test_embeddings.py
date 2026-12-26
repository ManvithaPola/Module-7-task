import math

import httpx
import pytest
from google.genai import errors as genai_errors

from search101.embeddings import Embedder, EmbeddingError, l2_normalise
from tests.conftest import DIM, FakeGenaiClient


def api_error(code):
    return genai_errors.APIError(code, {"error": {"code": code, "message": "boom", "status": "X"}})


def norm(v):
    return math.sqrt(sum(x * x for x in v))


def test_l2_normalise_gives_unit_vector_and_rejects_bad_input():
    assert norm(l2_normalise([3.0, 4.0])) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        l2_normalise([0.0, 0.0])
    with pytest.raises(ValueError):
        l2_normalise([1.0, float("nan")])


def test_vectors_have_configured_dimension_and_unit_length(embedder):
    vectors = embedder.embed_documents(["alpha", "beta"])
    assert len(vectors) == 2
    for v in vectors:
        assert len(v) == DIM and norm(v) == pytest.approx(1.0, abs=1e-9)


def test_task_types_model_and_dimension_sent_to_api(embedder, fake_client):
    embedder.embed_documents(["a doc"])
    embedder.embed_query("a query")
    assert [r["task_type"] for r in fake_client.requests] == ["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"]
    assert {r["model"] for r in fake_client.requests} == {"gemini-embedding-001"}
    assert {r["dim"] for r in fake_client.requests} == {DIM}


def test_batching_and_request_counter(fake_client):
    e = Embedder(model="m", dim=DIM, batch_size=50, client=fake_client, sleep=lambda s: None)
    out = e.embed_documents([f"text {i}" for i in range(120)])
    assert len(out) == 120
    assert [r["n"] for r in fake_client.requests] == [50, 50, 20]
    assert e.stats.snapshot() == {"requests": 3, "retries": 0, "texts": 120}


def test_transient_errors_are_retried_with_backoff():
    sleeps = []
    client = FakeGenaiClient(failures=[api_error(429), api_error(503), httpx.ConnectError("net")])
    e = Embedder(model="m", dim=DIM, client=client, sleep=sleeps.append)
    assert len(e.embed_query("hello")) == DIM
    assert e.stats.requests == 4 and e.stats.retries == 3
    assert len(sleeps) == 3 and sleeps[0] < sleeps[1] < sleeps[2]  # exponential


def test_permanent_errors_are_not_retried():
    client = FakeGenaiClient(failures=[api_error(400)])
    e = Embedder(model="m", dim=DIM, client=client, sleep=lambda s: None)
    with pytest.raises(EmbeddingError):
        e.embed_query("hello")
    assert e.stats.requests == 1 and e.stats.retries == 0


def test_retries_are_bounded():
    client = FakeGenaiClient(failures=[api_error(429)] * 50)
    e = Embedder(model="m", dim=DIM, client=client, max_retries=3, sleep=lambda s: None)
    with pytest.raises(EmbeddingError):
        e.embed_query("hello")
    assert e.stats.requests == 4


def test_wrong_dimension_and_count_are_rejected():
    wrong_dim = Embedder(model="m", dim=DIM, client=FakeGenaiClient(dim=512), sleep=lambda s: None)
    with pytest.raises(EmbeddingError, match="768"):
        wrong_dim.embed_query("hello")

    class ShortClient(FakeGenaiClient):
        def embed_content(self, **kw):
            response = super().embed_content(**kw)
            response.embeddings = response.embeddings[:1]
            return response

    with pytest.raises(EmbeddingError, match="Expected 2"):
        Embedder(model="m", dim=DIM, client=ShortClient(), sleep=lambda s: None).embed_documents(["a", "b"])


def test_empty_text_rejected(embedder):
    with pytest.raises(ValueError):
        embedder.embed_documents(["ok", "  "])


def test_api_key_never_appears_in_error_message():
    secret = "SECRET-KEY-VALUE-123"
    client = FakeGenaiClient(failures=[genai_errors.APIError(400, {"error": {"message": f"bad key {secret}"}})])
    e = Embedder(model="m", dim=DIM, api_key=secret, client=client, sleep=lambda s: None)
    with pytest.raises(EmbeddingError) as exc:
        e.embed_query("hello")
    assert secret not in str(exc.value)
