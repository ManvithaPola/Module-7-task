"""Load and validate documents.json. Malformed records are reported, never silently dropped."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .config import ALLOWED_COUNTRIES, ALLOWED_DEPARTMENTS, PROJECT_ROOT

DEFAULT_PATH = PROJECT_ROOT / "documents.json"
EXPECTED_DOC_COUNT = 38
REQUIRED_FIELDS = ("document_id", "title", "content", "department", "country", "tenant_id", "document_type")


class DatasetError(ValueError):
    """The dataset failed validation; the message lists every problem found."""


def validate_documents(docs, expected_count: int | None = EXPECTED_DOC_COUNT) -> list:
    """Return a list of human-readable problems (empty list = valid)."""
    if not isinstance(docs, list):
        return ["documents.json must contain a JSON list."]
    problems: list = []
    if expected_count is not None and len(docs) != expected_count:
        problems.append(f"expected {expected_count} documents, found {len(docs)}")
    ids = Counter()
    for position, doc in enumerate(docs, start=1):
        if not isinstance(doc, dict):
            problems.append(f"record #{position} is not an object")
            continue
        label = doc.get("document_id") if isinstance(doc.get("document_id"), str) else f"#{position}"
        for name in REQUIRED_FIELDS:
            value = doc.get(name)
            if not isinstance(value, str) or not value.strip():
                problems.append(f"{label}: field '{name}' is missing, empty or not a string")
        if isinstance(doc.get("document_id"), str):
            ids[doc["document_id"]] += 1
        if isinstance(doc.get("department"), str) and doc["department"] not in ALLOWED_DEPARTMENTS:
            problems.append(f"{label}: department '{doc['department']}' is not in the allow-list")
        if isinstance(doc.get("country"), str) and doc["country"] not in ALLOWED_COUNTRIES:
            problems.append(f"{label}: country '{doc['country']}' is not in the allow-list")
    problems += [f"duplicate document_id '{i}' ({n} times)" for i, n in ids.items() if n > 1]
    return problems


def load_documents(path: Path | str = DEFAULT_PATH, expected_count: int | None = EXPECTED_DOC_COUNT) -> list:
    with open(path, encoding="utf-8") as handle:
        docs = json.load(handle)
    problems = validate_documents(docs, expected_count)
    if problems:
        raise DatasetError("Dataset validation failed:\n  - " + "\n  - ".join(problems))
    return docs


def summarise(docs) -> dict:
    return {
        "count": len(docs),
        "by_tenant": dict(Counter(d["tenant_id"] for d in docs)),
        "by_department": dict(Counter(d["department"] for d in docs)),
        "by_country": dict(Counter(d["country"] for d in docs)),
        "by_document_type": dict(Counter(d["document_type"] for d in docs)),
    }


def main() -> None:
    docs = load_documents()
    print("documents.json is valid.")
    print(json.dumps(summarise(docs), indent=2))


if __name__ == "__main__":
    main()
