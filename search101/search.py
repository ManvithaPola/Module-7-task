"""Semantic search with Atlas $vectorSearch.

Security rule: the tenant restriction is part of the $vectorSearch pre-filter of EVERY query. `Searcher.search` requires a
tenant_id argument (supplied by the server after authentication, never by the request body) and refuses callers that try to
pass tenant_id through `filters`. Results are also checked after retrieval as a defence-in-depth guard, not as the control.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from .config import (ALLOWED_COUNTRIES, ALLOWED_DEPARTMENTS, DEFAULT_NUM_CANDIDATES, DEFAULT_TOP_K, FILTER_FIELDS,
                     MAX_NUM_CANDIDATES, MAX_QUERY_CHARS, MAX_TOP_K, MIN_QUERY_CHARS)

RESULT_FIELDS = ("document_id", "title", "content", "department", "country", "tenant_id", "document_type")
USER_FILTERS = {"department": ALLOWED_DEPARTMENTS, "country": ALLOWED_COUNTRIES}


class TenantLeakError(RuntimeError):
    """A result from another tenant came back from the database. Never returned to callers."""


def build_filter(filters: dict) -> dict:
    """{'tenant_id': 'company_A', 'department': 'HR'} -> {'$and': [{'tenant_id': {'$eq': ...}}, ...]}."""
    if not filters:
        raise ValueError("filters must not be empty")
    clauses = []
    for name, value in filters.items():
        if name not in FILTER_FIELDS:
            raise ValueError(f"cannot filter on '{name}'; allowed fields: {', '.join(FILTER_FIELDS)}")
        if not isinstance(value, str) or not value:
            raise ValueError(f"filter '{name}' must be a non-empty string")
        clauses.append({name: {"$eq": value}})
    return {"$and": clauses}


def _has_tenant_clause(flt: dict, tenant_id: str) -> bool:
    return {"tenant_id": {"$eq": tenant_id}} in flt.get("$and", [])


def build_pipeline(*, index_name: str, query_vector: list, tenant_id: str, department: str | None = None,
                   country: str | None = None, k: int = DEFAULT_TOP_K, exact: bool = False,
                   num_candidates: int | None = None) -> list:
    if not isinstance(tenant_id, str) or not tenant_id:
        raise ValueError("tenant_id is required")
    if not isinstance(k, int) or isinstance(k, bool) or not 1 <= k <= MAX_TOP_K:
        raise ValueError(f"k must be an integer between 1 and {MAX_TOP_K}")
    filters = {"tenant_id": tenant_id}  # always first, always present
    for name, value in (("department", department), ("country", country)):
        if value is not None:
            if value not in USER_FILTERS[name]:
                raise ValueError(f"unsupported {name} '{value}'; allowed: {', '.join(USER_FILTERS[name])}")
            filters[name] = value

    stage = {"index": index_name, "path": "embedding", "queryVector": query_vector, "limit": k,
             "filter": build_filter(filters)}
    if exact:
        stage["exact"] = True
    else:
        nc = DEFAULT_NUM_CANDIDATES if num_candidates is None else num_candidates
        if not isinstance(nc, int) or isinstance(nc, bool) or not k <= nc <= MAX_NUM_CANDIDATES:
            raise ValueError(f"num_candidates must be an integer between k ({k}) and {MAX_NUM_CANDIDATES}")
        stage["numCandidates"] = nc
    if not _has_tenant_clause(stage["filter"], tenant_id):  # cannot happen; kept so no refactor can silently drop it
        raise TenantLeakError("tenant filter missing from vector search stage")
    project = {"_id": 0, **{f: 1 for f in RESULT_FIELDS}, "score": {"$meta": "vectorSearchScore"}}
    return [{"$vectorSearch": stage}, {"$project": project}]


@dataclass
class SearchResponse:
    results: list
    timing: dict  # embed_ms, search_ms, total_ms
    mode: str  # "ann" or "exact"
    k: int
    num_candidates: int | None = None
    query: str = field(default="", repr=False)


class Searcher:
    def __init__(self, collection, embedder, index_name: str):
        self.collection = collection
        self.embedder = embedder
        self.index_name = index_name

    def search(self, query: str, *, tenant_id: str, department: str | None = None, country: str | None = None,
               k: int = DEFAULT_TOP_K, exact: bool = False, num_candidates: int | None = None,
               query_vector: list | None = None) -> SearchResponse:
        if not isinstance(query, str) or not MIN_QUERY_CHARS <= len(query.strip()) <= MAX_QUERY_CHARS:
            raise ValueError(f"query must be {MIN_QUERY_CHARS}-{MAX_QUERY_CHARS} characters")
        started = time.perf_counter()

        embed_ms = 0.0  # stays 0 when a ready-made query_vector is reused (ANN-vs-exact sweeps)
        if query_vector is None:
            t = time.perf_counter()
            query_vector = self.embedder.embed_query(query.strip())
            embed_ms = (time.perf_counter() - t) * 1000

        pipeline = build_pipeline(index_name=self.index_name, query_vector=query_vector, tenant_id=tenant_id,
                                  department=department, country=country, k=k, exact=exact,
                                  num_candidates=num_candidates)
        t = time.perf_counter()
        results = list(self.collection.aggregate(pipeline))
        search_ms = (time.perf_counter() - t) * 1000

        for doc in results:
            if doc.get("tenant_id") != tenant_id:
                raise TenantLeakError("cross-tenant document returned by the database; response withheld")
        for doc in results:
            doc["score"] = round(float(doc["score"]), 6)
        total_ms = (time.perf_counter() - started) * 1000
        return SearchResponse(
            results=results,
            timing={"embed_ms": round(embed_ms, 2), "search_ms": round(search_ms, 2), "total_ms": round(total_ms, 2)},
            mode="exact" if exact else "ann",
            k=k,
            num_candidates=None if exact else pipeline[0]["$vectorSearch"]["numCandidates"],
            query=query,
        )
