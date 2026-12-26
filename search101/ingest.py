"""MongoDB connection and idempotent ingestion.

Idempotency has three layers:
  1. a UNIQUE index on document_id, so a document can exist only once;
  2. upserts keyed on document_id, so re-running never inserts a duplicate;
  3. a content hash over (model | dimensions | task type | embedded text), so unchanged documents are NOT embedded again.
A document whose text is unchanged but whose metadata changed (e.g. tenant_id) is updated WITHOUT a new embedding call.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from pymongo import ASCENDING, MongoClient, UpdateOne

from .config import EMBED_TASK_DOCUMENT, PROJECT_ROOT, Settings, load_settings, exit_on_config_error
from .dataset import load_documents
from .embeddings import Embedder

SOURCE_FIELDS = ("document_id", "title", "content", "department", "country", "tenant_id", "document_type")
INGEST_LOG = PROJECT_ROOT / "results" / "ingest_log.jsonl"


def connect(settings: Settings) -> MongoClient:
    client = MongoClient(settings.mongodb_uri, appname="search101", serverSelectionTimeoutMS=15000)
    client.admin.command("ping")
    return client


def get_collection(settings: Settings, client: MongoClient | None = None):
    client = client or connect(settings)
    return client[settings.db_name][settings.collection_name]


def text_for_embedding(doc: dict) -> str:
    return f"{doc['title']}. {doc['content']}"


def content_hash(doc: dict, model: str, dim: int) -> str:
    payload = f"{model}|{dim}|{EMBED_TASK_DOCUMENT}|{text_for_embedding(doc)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class IngestReport:
    source_documents: int
    inserted: int
    updated_embedding: int  # text/model/dimension changed -> re-embedded
    updated_metadata: int  # only metadata changed -> no embedding call
    unchanged: int
    embedding_requests: int  # embedding API requests made during THIS run
    texts_embedded: int
    documents_in_collection: int
    orphans_in_collection: int  # stored documents not present in the source (reported, never deleted)
    model: str
    dim: int

    def as_dict(self) -> dict:
        return asdict(self)


def ingest(coll, docs: list, embedder: Embedder) -> IngestReport:
    coll.create_index([("document_id", ASCENDING)], unique=True, name="uniq_document_id")

    existing = {d["document_id"]: d for d in coll.find({}, {"_id": 0, "embedding": 0})}
    before = embedder.stats.snapshot()

    to_embed: list = []  # (doc, hash, is_new)
    metadata_updates: list = []
    unchanged = 0
    for doc in docs:
        digest = content_hash(doc, embedder.model, embedder.dim)
        stored = existing.get(doc["document_id"])
        if stored is None:
            to_embed.append((doc, digest, True))
        elif stored.get("content_hash") != digest:
            to_embed.append((doc, digest, False))
        elif any(stored.get(f) != doc[f] for f in SOURCE_FIELDS):
            metadata_updates.append(doc)
        else:
            unchanged += 1

    operations: list = []
    if to_embed:
        vectors = embedder.embed_documents([text_for_embedding(d) for d, _, _ in to_embed])
        now = datetime.now(timezone.utc)
        for (doc, digest, _), vector in zip(to_embed, vectors):
            fields = {f: doc[f] for f in SOURCE_FIELDS}
            fields.update(embedding=vector, embedding_model=embedder.model, embedding_dim=embedder.dim,
                          content_hash=digest, ingested_at=now)
            operations.append(UpdateOne({"document_id": doc["document_id"]}, {"$set": fields}, upsert=True))
    for doc in metadata_updates:
        operations.append(UpdateOne({"document_id": doc["document_id"]}, {"$set": {f: doc[f] for f in SOURCE_FIELDS}}))
    if operations:
        coll.bulk_write(operations, ordered=False)

    after = embedder.stats.snapshot()
    source_ids = {d["document_id"] for d in docs}
    return IngestReport(
        source_documents=len(docs),
        inserted=sum(1 for _, _, is_new in to_embed if is_new),
        updated_embedding=sum(1 for _, _, is_new in to_embed if not is_new),
        updated_metadata=len(metadata_updates),
        unchanged=unchanged,
        embedding_requests=after["requests"] - before["requests"],
        texts_embedded=after["texts"] - before["texts"],
        documents_in_collection=coll.count_documents({}),
        orphans_in_collection=len(set(existing) - source_ids),
        model=embedder.model,
        dim=embedder.dim,
    )


def log_ingest(report: IngestReport, collection_name: str, path: Path = INGEST_LOG) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {"timestamp": datetime.now(timezone.utc).isoformat(), "collection": collection_name, **report.as_dict()}
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")


@exit_on_config_error
def main() -> None:
    settings = load_settings()
    docs = load_documents()
    coll = get_collection(settings)
    report = ingest(coll, docs, Embedder.from_settings(settings))
    log_ingest(report, settings.collection_name)
    print(f"Ingest into {settings.db_name}.{settings.collection_name} ({settings.embed_model}, {settings.embed_dim} dims)")
    for key, value in report.as_dict().items():
        print(f"  {key}: {value}")
    print("Next: python -m search101.index   (create/check the vector index)")


if __name__ == "__main__":
    main()
