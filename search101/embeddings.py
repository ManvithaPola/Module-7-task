"""Gemini embeddings: one model + one dimension for documents AND queries.

* Documents use task_type RETRIEVAL_DOCUMENT, queries use RETRIEVAL_QUERY.
* gemini-embedding-001 returns non-unit vectors when output_dimensionality < 3072, so every vector is L2-normalised.
* Transient errors (429 / 5xx / network) are retried with bounded exponential back-off; permanent errors are not.
* `stats` counts every request sent to the API: this is the number the idempotency check relies on.
"""
from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from .config import EMBED_TASK_DOCUMENT, EMBED_TASK_QUERY, Settings

RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class EmbeddingError(RuntimeError):
    """The embedding service failed permanently or retries were exhausted. Never contains the API key."""


@dataclass
class EmbeddingStats:
    requests: int = 0  # embed_content requests sent, including retries
    retries: int = 0
    texts: int = 0  # texts successfully embedded

    def snapshot(self) -> dict:
        return {"requests": self.requests, "retries": self.retries, "texts": self.texts}


def l2_normalise(vec) -> list:
    values = [float(x) for x in vec]
    if not all(math.isfinite(x) for x in values):
        raise ValueError("vector contains NaN or infinity")
    norm = math.sqrt(sum(x * x for x in values))
    if norm == 0.0:
        raise ValueError("cannot normalise a zero vector")
    return [x / norm for x in values]


class Embedder:
    def __init__(self, *, model: str, dim: int, batch_size: int = 50, api_key: str | None = None, client=None,
                 max_retries: int = 6, sleep=time.sleep):
        if client is None and not api_key:
            raise EmbeddingError("GEMINI_API_KEY is required to create an embedding client.")
        self.model, self.dim, self.batch_size = model, dim, batch_size
        self.max_retries = max_retries
        self.stats = EmbeddingStats()
        self._api_key = api_key
        self._client = client if client is not None else genai.Client(api_key=api_key)
        self._sleep = sleep

    @classmethod
    def from_settings(cls, settings: Settings, **kwargs) -> "Embedder":
        return cls(model=settings.embed_model, dim=settings.embed_dim, batch_size=settings.embed_batch_size,
                   api_key=settings.gemini_api_key, **kwargs)

    @property
    def client(self):
        return self._client

    def embed(self, texts, task_type: str) -> list:
        """Return one validated, L2-normalised vector per text (in order)."""
        texts = list(texts)
        if any(not isinstance(t, str) or not t.strip() for t in texts):
            raise ValueError("every text to embed must be a non-empty string")
        vectors: list = []
        for start in range(0, len(texts), self.batch_size):
            vectors.extend(self._embed_batch(texts[start:start + self.batch_size], task_type))
        return vectors

    def embed_documents(self, texts) -> list:
        return self.embed(texts, EMBED_TASK_DOCUMENT)

    def embed_query(self, text: str) -> list:
        return self.embed([text], EMBED_TASK_QUERY)[0]

    def _safe(self, exc: Exception) -> str:
        message = str(exc)
        if self._api_key:
            message = message.replace(self._api_key, "***")
        return message[:300]

    def _embed_batch(self, batch: list, task_type: str) -> list:
        config = types.EmbedContentConfig(task_type=task_type, output_dimensionality=self.dim)
        attempt = 0
        while True:
            self.stats.requests += 1
            try:
                response = self._client.models.embed_content(model=self.model, contents=batch, config=config)
                break
            except genai_errors.APIError as exc:
                code = getattr(exc, "code", None)
                if code not in RETRYABLE_STATUS:
                    raise EmbeddingError(f"Embedding request rejected (HTTP {code}): {self._safe(exc)}. "
                                         "Check GEMINI_API_KEY, EMBED_MODEL and EMBED_DIM.") from None
                failure = f"HTTP {code}"
            except (httpx.TransportError, ConnectionError, TimeoutError) as exc:
                failure = type(exc).__name__
            if attempt >= self.max_retries:
                raise EmbeddingError(f"Embedding service still failing after {self.max_retries} retries ({failure}).") from None
            self.stats.retries += 1
            self._sleep(min(30.0, 2.0 ** attempt) + random.uniform(0, 0.5))
            attempt += 1

        embeddings = getattr(response, "embeddings", None) or []
        if len(embeddings) != len(batch):
            raise EmbeddingError(f"Expected {len(batch)} embeddings, received {len(embeddings)}.")
        out = []
        for item in embeddings:
            values = list(item.values)
            if len(values) != self.dim:
                raise EmbeddingError(f"Expected {self.dim} dimensions, received {len(values)}.")
            try:
                out.append(l2_normalise(values))
            except ValueError as exc:
                raise EmbeddingError(f"Invalid embedding vector: {exc}") from None
        self.stats.texts += len(out)
        return out
