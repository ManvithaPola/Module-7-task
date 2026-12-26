import hashlib
import json
from types import SimpleNamespace

import mongomock
import pytest

from search101.config import PROJECT_ROOT
from search101.embeddings import Embedder

DIM = 768
KEY_A = "test-key-company-a-0123456789"
KEY_B = "test-key-company-b-0123456789"


def fake_vector(text: str, dim: int = DIM) -> list:
    """Deterministic, non-normalised vector derived from the text (stands in for the Gemini API)."""
    out, counter = [], 0
    while len(out) < dim:
        digest = hashlib.sha256(f"{text}|{counter}".encode()).digest()
        out.extend((b - 127.5) / 50 for b in digest)
        counter += 1
    return out[:dim]


class FakeGenaiClient:
    """Mimics client.models.embed_content; can be told to fail first."""

    def __init__(self, dim: int = DIM, failures=None):
        self.models = self
        self.dim = dim
        self.failures = list(failures or [])
        self.requests = []

    def embed_content(self, *, model, contents, config):
        self.requests.append({"model": model, "n": len(contents), "task_type": config.task_type,
                              "dim": config.output_dimensionality})
        if self.failures:
            raise self.failures.pop(0)
        return SimpleNamespace(embeddings=[SimpleNamespace(values=fake_vector(t, self.dim)) for t in contents])


@pytest.fixture
def docs():
    return json.loads((PROJECT_ROOT / "documents.json").read_text(encoding="utf-8"))


@pytest.fixture
def fake_client():
    return FakeGenaiClient()


@pytest.fixture
def embedder(fake_client):
    return Embedder(model="gemini-embedding-001", dim=DIM, batch_size=50, client=fake_client, sleep=lambda s: None)


class MongomockCollection:
    """Test double: mongomock's bulk_write is not compatible with the newest pymongo operation objects
    (it fails on a `sort` argument), so UpdateOne operations are replayed as update_one calls. Everything else is delegated."""

    def __init__(self, collection):
        self._c = collection

    def bulk_write(self, operations, ordered=True):
        for op in operations:
            self._c.update_one(op._filter, op._doc, upsert=bool(op._upsert))

    def __getattr__(self, name):
        return getattr(self._c, name)


@pytest.fixture
def coll():
    return MongomockCollection(mongomock.MongoClient()["test_db"]["documents"])
