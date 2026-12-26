import copy
import json

import pytest

from search101 import config, dataset
from search101.config import ConfigError, load_settings, parse_api_keys

GOOD_ENV = {"MONGODB_URI": "mongodb+srv://u:p@host/", "GEMINI_API_KEY": "abc123",
            "API_KEYS": "aaaaaaaaaaaaaaaa1:company_A,bbbbbbbbbbbbbbbb2:company_B"}


# ---- dataset ----
def test_dataset_has_38_unique_valid_documents():
    docs = dataset.load_documents()
    assert len(docs) == 38
    assert len({d["document_id"] for d in docs}) == 38


def test_required_metadata_present_and_values_match_allow_lists(docs):
    for d in docs:
        for field in dataset.REQUIRED_FIELDS:
            assert isinstance(d[field], str) and d[field].strip()
    assert {d["department"] for d in docs} == set(config.ALLOWED_DEPARTMENTS)
    assert {d["country"] for d in docs} == set(config.ALLOWED_COUNTRIES)
    assert {d["tenant_id"] for d in docs} == {"company_A", "company_B"}


def test_malformed_records_are_reported_not_dropped(docs, tmp_path):
    bad = copy.deepcopy(docs)
    bad[0]["content"] = "  "
    del bad[1]["tenant_id"]
    bad[2]["document_id"] = bad[3]["document_id"]
    bad.append("not an object")
    text = " | ".join(dataset.validate_documents(bad))
    assert "expected 38" in text and "content" in text and "tenant_id" in text
    assert "duplicate document_id" in text and "not an object" in text

    path = tmp_path / "bad.json"
    path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(dataset.DatasetError) as exc:
        dataset.load_documents(path)
    assert "duplicate document_id" in str(exc.value)


# ---- config ----
def test_settings_load_and_hide_secrets_in_repr():
    s = load_settings(GOOD_ENV, require_api_keys=True)
    assert s.embed_model == "gemini-embedding-001" and s.embed_dim == 768 and s.embed_batch_size == 50
    assert (s.db_name, s.collection_name, s.index_name) == ("enterprise_ai", "documents", "vector_index")
    text = repr(s)
    assert "abc123" not in text and "aaaaaaaaaaaaaaaa1" not in text and "mongodb+srv" not in text


def test_template_placeholders_are_rejected_without_echoing_values():
    env = {"MONGODB_URI": "mongodb+srv://<user>:<password>@<cluster-host>/", "GEMINI_API_KEY": "<your Gemini API key>",
           "API_KEYS": "<long-random-key-a>:company_A,<long-random-key-b>:company_B"}
    with pytest.raises(ConfigError) as exc:
        load_settings(env, require_api_keys=True)
    message = str(exc.value)
    assert "MONGODB_URI" in message and "GEMINI_API_KEY" in message and "API_KEYS" in message
    assert "<password>" not in message and "<your Gemini API key>" not in message


@pytest.mark.parametrize("raw", ["", "short:company_A", "aaaaaaaaaaaaaaaa1", "aaaaaaaaaaaaaaaa1:bad tenant!",
                                 "aaaaaaaaaaaaaaaa1:company_A,aaaaaaaaaaaaaaaa1:company_B"])
def test_bad_api_keys_rejected(raw):
    with pytest.raises(ConfigError) as exc:
        parse_api_keys(raw)
    assert "aaaaaaaaaaaaaaaa1" not in str(exc.value)


def test_api_keys_parse():
    assert parse_api_keys(GOOD_ENV["API_KEYS"]) == {"aaaaaaaaaaaaaaaa1": "company_A", "bbbbbbbbbbbbbbbb2": "company_B"}


def test_invalid_numbers_rejected():
    with pytest.raises(ConfigError):
        load_settings({**GOOD_ENV, "EMBED_DIM": "abc"})
    with pytest.raises(ConfigError):
        load_settings({**GOOD_ENV, "EMBED_BATCH_SIZE": "0"})
