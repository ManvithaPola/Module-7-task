import copy

from search101.embeddings import Embedder
from search101.ingest import content_hash, ingest, text_for_embedding
from tests.conftest import DIM, FakeGenaiClient


def new_embedder(**kw):
    client = FakeGenaiClient()
    return Embedder(model=kw.get("model", "gemini-embedding-001"), dim=DIM, client=client, sleep=lambda s: None), client


def test_first_load_inserts_all_and_second_load_makes_zero_embedding_calls(coll, docs):
    e1, c1 = new_embedder()
    first = ingest(coll, docs, e1)
    assert (first.inserted, first.unchanged, first.documents_in_collection) == (38, 0, 38)
    assert first.embedding_requests == 1 and first.texts_embedded == 38 and len(c1.requests) == 1

    e2, c2 = new_embedder()
    second = ingest(coll, docs, e2)
    assert (second.inserted, second.updated_embedding, second.updated_metadata, second.unchanged) == (0, 0, 0, 38)
    assert second.embedding_requests == 0 and c2.requests == []
    assert second.documents_in_collection == 38 == coll.count_documents({})


def test_unique_index_on_document_id_exists_and_blocks_duplicates(coll, docs):
    import pytest
    from pymongo.errors import DuplicateKeyError
    ingest(coll, docs, new_embedder()[0])
    assert any(i.get("unique") and i["key"] == [("document_id", 1)] for i in coll.index_information().values())
    with pytest.raises(DuplicateKeyError):
        coll.insert_one({"document_id": "HR001"})


def test_stored_record_has_vector_model_dimension_and_hash(coll, docs):
    ingest(coll, docs, new_embedder()[0])
    rec = coll.find_one({"document_id": "HR001"})
    assert len(rec["embedding"]) == DIM
    assert rec["embedding_model"] == "gemini-embedding-001" and rec["embedding_dim"] == DIM
    assert rec["content_hash"] == content_hash(docs[0], "gemini-embedding-001", DIM)
    assert rec["tenant_id"] == "company_A" and rec["department"] == "HR" and rec["country"] == "India"


def test_changed_text_is_re_embedded_alone(coll, docs):
    ingest(coll, docs, new_embedder()[0])
    edited = copy.deepcopy(docs)
    edited[5]["content"] += " Extra sentence."
    embedder, client = new_embedder()
    report = ingest(coll, edited, embedder)
    assert (report.updated_embedding, report.inserted, report.unchanged) == (1, 0, 37)
    assert report.embedding_requests == 1 and client.requests[0]["n"] == 1
    assert report.documents_in_collection == 38
    assert coll.find_one({"document_id": edited[5]["document_id"]})["content"].endswith("Extra sentence.")


def test_metadata_only_change_updates_without_embedding(coll, docs):
    ingest(coll, docs, new_embedder()[0])
    edited = copy.deepcopy(docs)
    edited[0]["department"] = "Operations"
    embedder, client = new_embedder()
    report = ingest(coll, edited, embedder)
    assert (report.updated_metadata, report.updated_embedding, report.embedding_requests) == (1, 0, 0)
    assert coll.find_one({"document_id": "HR001"})["department"] == "Operations"


def test_model_or_dimension_change_re_embeds_everything(coll, docs):
    ingest(coll, docs, new_embedder()[0])
    embedder, _ = new_embedder(model="some-other-model")
    report = ingest(coll, docs, embedder)
    assert report.updated_embedding == 38 and report.documents_in_collection == 38


def test_orphans_are_reported_but_never_deleted(coll, docs):
    ingest(coll, docs, new_embedder()[0])
    report = ingest(coll, docs[:-1], new_embedder()[0])
    assert report.orphans_in_collection == 1 and report.documents_in_collection == 38


def test_text_for_embedding_uses_title_and_content(docs):
    assert text_for_embedding(docs[0]) == f"{docs[0]['title']}. {docs[0]['content']}"
