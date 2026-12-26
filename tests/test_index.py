import pytest

from search101.config import FILTER_FIELDS
from search101.index import IndexNotReadyError, ensure_vector_index, index_definition, wait_until_queryable


def test_index_definition_declares_vector_and_every_filter_field():
    definition = index_definition(768)
    vector = [f for f in definition["fields"] if f["type"] == "vector"]
    assert vector == [{"type": "vector", "path": "embedding", "numDimensions": 768, "similarity": "cosine"}]
    assert {f["path"] for f in definition["fields"] if f["type"] == "filter"} == set(FILTER_FIELDS)
    assert {"tenant_id", "department", "country"} <= set(FILTER_FIELDS)


class FakeSearchCollection:
    def __init__(self, indexes=None, listed_after_polls=0, status_sequence=None):
        self.indexes = list(indexes or [])
        self.created, self.updated = [], []
        self.polls = 0
        self.listed_after = listed_after_polls
        self.status_sequence = list(status_sequence or [])

    def list_search_indexes(self):
        self.polls += 1
        if self.created and self.polls <= self.listed_after:
            return iter([])
        return iter(self.indexes + [dict(i) for i in self.created])

    def create_search_index(self, model):
        doc = model.document
        self.created.append({"name": doc["name"], "queryable": True, "status": "READY", "latestDefinition": doc["definition"]})

    def update_search_index(self, name, definition):
        self.updated.append((name, definition))

    def count_documents(self, _):
        return 0


def existing(definition, **kw):
    return {"name": "vector_index", "queryable": True, "status": "READY", "latestDefinition": definition, **kw}


def test_creates_missing_index_and_waits_for_it_to_be_listed():
    coll = FakeSearchCollection(listed_after_polls=2)
    info = ensure_vector_index(coll, "vector_index", 768, sleep=lambda s: None)
    assert info["action"] == "created" and len(coll.created) == 1 and info["queryable"]
    assert coll.created[0]["latestDefinition"] == index_definition(768)


def test_matching_index_is_left_alone():
    coll = FakeSearchCollection([existing(index_definition(768))])
    info = ensure_vector_index(coll, "vector_index", 768, sleep=lambda s: None)
    assert info["action"] == "unchanged" and not coll.created and not coll.updated


def test_index_with_wrong_dimensions_is_updated_not_duplicated():
    coll = FakeSearchCollection([existing(index_definition(1536))])
    info = ensure_vector_index(coll, "vector_index", 768, sleep=lambda s: None)
    assert info["action"] == "updated" and coll.updated == [("vector_index", index_definition(768))] and not coll.created


def test_missing_filter_field_triggers_update():
    definition = index_definition(768)
    definition["fields"] = [f for f in definition["fields"] if f.get("path") != "tenant_id"]
    coll = FakeSearchCollection([existing(definition)])
    assert ensure_vector_index(coll, "vector_index", 768, sleep=lambda s: None)["action"] == "updated"


def test_failed_build_and_timeout_are_reported():
    with pytest.raises(IndexNotReadyError, match="failed"):
        wait_until_queryable(FakeSearchCollection([existing({}, status="FAILED", queryable=False)]), "vector_index",
                             sleep=lambda s: None)
    with pytest.raises(IndexNotReadyError, match="not queryable"):
        wait_until_queryable(FakeSearchCollection([existing({}, status="BUILDING", queryable=False)]), "vector_index",
                             timeout_s=0, sleep=lambda s: None)
