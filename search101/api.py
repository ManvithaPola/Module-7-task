"""FastAPI service: POST /search. The tenant is derived from the X-API-Key header on the server, never from the body."""
from __future__ import annotations

import hmac
from typing import Annotated, Literal, Optional

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from pymongo.errors import PyMongoError

from .config import (ALLOWED_COUNTRIES, ALLOWED_DEPARTMENTS, DEFAULT_TOP_K, MAX_QUERY_CHARS, MAX_TOP_K, MIN_QUERY_CHARS,
                     load_settings)
from .embeddings import Embedder, EmbeddingError
from .search import Searcher, TenantLeakError

Department = Literal[ALLOWED_DEPARTMENTS]  # type: ignore[valid-type]
Country = Literal[ALLOWED_COUNTRIES]  # type: ignore[valid-type]


class SearchRequest(BaseModel):
    """Unknown fields (e.g. tenant_id) are rejected with HTTP 422."""
    model_config = ConfigDict(extra="forbid")

    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=MIN_QUERY_CHARS, max_length=MAX_QUERY_CHARS)]
    department: Optional[Department] = None
    country: Optional[Country] = None
    k: int = Field(DEFAULT_TOP_K, ge=1, le=MAX_TOP_K)
    exact: bool = False


class SearchHit(BaseModel):
    document_id: str
    title: str
    content: str
    department: str
    country: str
    tenant_id: str
    document_type: str
    score: float


class SearchReply(BaseModel):
    query: str
    k: int
    mode: Literal["ann", "exact"]
    num_candidates: Optional[int]
    count: int
    results: list[SearchHit]
    timing: dict[str, float]


def resolve_tenant(api_keys: dict, presented: str | None) -> str | None:
    """Constant-time comparison against every configured key; returns the tenant or None."""
    if not presented:
        return None
    tenant = None
    for key, key_tenant in api_keys.items():
        if hmac.compare_digest(key.encode("utf-8"), presented.encode("utf-8")):
            tenant = key_tenant
    return tenant


def create_app(*, api_keys: dict | None = None, searcher: Searcher | None = None) -> FastAPI:
    if api_keys is None or searcher is None:
        settings = load_settings(require_api_keys=True)
        if api_keys is None:
            api_keys = settings.api_keys
        if searcher is None:
            from .ingest import get_collection
            searcher = Searcher(get_collection(settings), Embedder.from_settings(settings), settings.index_name)

    app = FastAPI(title="Enterprise Semantic Search API (SEARCH-101)")

    def caller_tenant(x_api_key: Optional[str] = Header(default=None)) -> str:
        tenant = resolve_tenant(api_keys, x_api_key)
        if tenant is None:
            raise HTTPException(status_code=401, detail="Invalid or missing API key",
                                headers={"WWW-Authenticate": "ApiKey"})
        return tenant

    @app.post("/search", response_model=SearchReply)
    def search(body: SearchRequest, tenant: str = Depends(caller_tenant)) -> SearchReply:
        try:
            response = searcher.search(body.query, tenant_id=tenant, department=body.department,
                                       country=body.country, k=body.k, exact=body.exact)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
        except EmbeddingError:
            raise HTTPException(status_code=502, detail="Embedding service unavailable")
        except PyMongoError:
            raise HTTPException(status_code=503, detail="Search database unavailable")
        except TenantLeakError:
            raise HTTPException(status_code=500, detail="Internal error")
        return SearchReply(query=body.query, k=response.k, mode=response.mode, num_candidates=response.num_candidates,
                           count=len(response.results), results=response.results, timing=response.timing)

    return app
