"""Atlas Vector Search index: create or update safely, then wait until it is queryable AND covers every document."""
from __future__ import annotations

import json
import time

from pymongo.errors import OperationFailure
from pymongo.operations import SearchIndexModel

from .config import FILTER_FIELDS, load_settings, exit_on_config_error
from .ingest import get_collection


class IndexNotReadyError(RuntimeError):
    pass


def index_definition(dim: int) -> dict:
    """Vector field + every field that a $vectorSearch pre-filter uses (tenant_id is mandatory in every query)."""
    return {"fields": [{"type": "vector", "path": "embedding", "numDimensions": dim, "similarity": "cosine"}]
            + [{"type": "filter", "path": name} for name in FILTER_FIELDS]}


def _comparable(definition: dict) -> list:
    keys = ("type", "path", "numDimensions", "similarity")
    return sorted(tuple(str(f.get(k)) for k in keys) for f in definition.get("fields", []))


def find_index(coll, name: str):
    return next((i for i in coll.list_search_indexes() if i.get("name") == name), None)


def wait_until_queryable(coll, name: str, timeout_s: float = 600, poll_s: float = 5, sleep=time.sleep) -> dict:
    deadline = time.monotonic() + timeout_s
    while True:
        idx = find_index(coll, name)  # a new index can take a few seconds to be listed
        if idx is not None:
            if idx.get("status") == "FAILED":
                raise IndexNotReadyError(f"Index '{name}' build failed; check the Atlas UI for details.")
            if idx.get("queryable") and idx.get("status", "READY") == "READY":
                return idx
        if time.monotonic() > deadline:
            raise IndexNotReadyError(f"Index '{name}' not queryable after {timeout_s:.0f}s; check the Atlas UI and retry.")
        sleep(poll_s)


def wait_until_searchable(coll, name: str, timeout_s: float = 600, poll_s: float = 5, sleep=time.sleep) -> int:
    """Admin readiness probe (not a user search path): an index can be queryable before every document is indexed."""
    total = coll.count_documents({})
    if total == 0:
        return 0
    expected = min(total, 100)
    probe_vector = coll.find_one({}, {"embedding": 1, "_id": 0})["embedding"]
    stage = {"index": name, "path": "embedding", "queryVector": probe_vector, "exact": True, "limit": expected}
    deadline = time.monotonic() + timeout_s
    while True:
        found = len(list(coll.aggregate([{"$vectorSearch": stage}, {"$project": {"_id": 1}}])))
        if found >= expected:
            return found
        if time.monotonic() > deadline:
            raise IndexNotReadyError(f"Index '{name}' returns {found}/{expected} documents after {timeout_s:.0f}s.")
        sleep(poll_s)


def ensure_vector_index(coll, name: str, dim: int, timeout_s: float = 600, poll_s: float = 5, sleep=time.sleep) -> dict:
    wanted = index_definition(dim)
    current = find_index(coll, name)
    if current is None:
        try:
            coll.create_search_index(SearchIndexModel(definition=wanted, name=name, type="vectorSearch"))
            action = "created"
        except OperationFailure as exc:
            if "already exists" not in str(exc).lower():
                raise
            action = "unchanged"
    elif _comparable(current.get("latestDefinition", {})) != _comparable(wanted):
        coll.update_search_index(name, wanted)
        action = "updated"
    else:
        action = "unchanged"
    idx = wait_until_queryable(coll, name, timeout_s, poll_s, sleep)
    searchable = wait_until_searchable(coll, name, timeout_s, poll_s, sleep)
    return {"name": name, "action": action, "queryable": True, "searchable_documents": searchable,
            "definition": idx.get("latestDefinition", wanted)}


@exit_on_config_error
def main() -> None:
    settings = load_settings()
    coll = get_collection(settings)
    if coll.count_documents({}) == 0:
        print("Collection is empty - run: python -m search101.ingest   (ingest first)")
    info = ensure_vector_index(coll, settings.index_name, settings.embed_dim)
    print(f"Index '{info['name']}' on {settings.db_name}.{settings.collection_name}: {info['action']}, queryable, "
          f"{info['searchable_documents']} documents searchable")
    print(json.dumps(info["definition"], indent=2))


if __name__ == "__main__":
    main()
