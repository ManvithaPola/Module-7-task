"""Configuration. Variable names come from env.template. Secret values are never printed or put in errors."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Values seen in documents.json (checked against the file by tests/test_dataset.py).
ALLOWED_DEPARTMENTS = ("HR", "IT", "Finance", "Operations", "Engineering")
ALLOWED_COUNTRIES = ("India", "USA")
FILTER_FIELDS = ("department", "country", "tenant_id", "document_type")  # declared as filter fields in the index

DEFAULT_TOP_K = 5
MAX_TOP_K = 20
MIN_QUERY_CHARS, MAX_QUERY_CHARS = 3, 500
DEFAULT_NUM_CANDIDATES = 100  # ANN setting used by the API; 20 x the default top-k. See results/ for the measured comparison.
MAX_NUM_CANDIDATES = 10_000  # Atlas Vector Search upper bound

EMBED_TASK_DOCUMENT = "RETRIEVAL_DOCUMENT"
EMBED_TASK_QUERY = "RETRIEVAL_QUERY"

MIN_API_KEY_CHARS = 16
_TENANT_RE = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")


class ConfigError(RuntimeError):
    """Raised for missing or invalid configuration. Messages name variables, never values."""


@dataclass(frozen=True)
class Settings:
    mongodb_uri: str = field(repr=False)
    gemini_api_key: str = field(repr=False)
    embed_model: str
    embed_dim: int
    embed_batch_size: int
    db_name: str
    collection_name: str
    index_name: str
    api_keys: dict = field(default_factory=dict, repr=False)  # api key -> tenant_id


def exit_on_config_error(main):
    """Decorator for command-line entry points: print the (secret-safe) message instead of a traceback."""
    import functools
    import sys

    @functools.wraps(main)
    def wrapper(*args, **kwargs):
        try:
            return main(*args, **kwargs)
        except ConfigError as exc:
            sys.exit(f"ERROR: {exc}")
    return wrapper


def is_placeholder(value: str | None) -> bool:
    """env.template placeholders look like <your Gemini API key> or ...://<user>:<password>@..."""
    return value is None or not value.strip() or ("<" in value and ">" in value)


def parse_api_keys(raw: str | None) -> dict:
    """Parse 'key:tenant,key:tenant' into {key: tenant}. Errors mention the entry position only."""
    if is_placeholder(raw):
        raise ConfigError("API_KEYS is missing or still contains the env.template placeholder.")
    mapping: dict = {}
    for position, entry in enumerate(raw.split(","), start=1):
        entry = entry.strip()
        if ":" not in entry:
            raise ConfigError(f"API_KEYS entry #{position} must look like key:tenant.")
        key, tenant = entry.rsplit(":", 1)
        key, tenant = key.strip(), tenant.strip()
        if is_placeholder(key):
            raise ConfigError(f"API_KEYS entry #{position} still contains a placeholder key.")
        if len(key) < MIN_API_KEY_CHARS:
            raise ConfigError(f"API_KEYS entry #{position}: key must be at least {MIN_API_KEY_CHARS} characters.")
        if not _TENANT_RE.match(tenant):
            raise ConfigError(f"API_KEYS entry #{position}: tenant must match {_TENANT_RE.pattern}.")
        if key in mapping:
            raise ConfigError(f"API_KEYS entry #{position} repeats an earlier key.")
        mapping[key] = tenant
    return mapping


def _int(env: dict, name: str, default: int, problems: list) -> int:
    raw = env.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError:
        problems.append(f"{name} must be an integer.")
        return default
    if value <= 0:
        problems.append(f"{name} must be positive.")
    return value


def load_settings(env: dict | None = None, *, require_api_keys: bool = False, load_dotenv_file: bool = True) -> Settings:
    """Read configuration from the environment (and a local .env file, which never overrides real env vars)."""
    if env is None:
        if load_dotenv_file:
            try:
                from dotenv import load_dotenv
                load_dotenv(PROJECT_ROOT / ".env", override=False)
            except ImportError:
                pass
        env = dict(os.environ)

    problems: list = []
    for name in ("MONGODB_URI", "GEMINI_API_KEY"):
        if is_placeholder(env.get(name)):
            problems.append(f"{name} is missing or still contains the env.template placeholder.")

    api_keys: dict = {}
    if require_api_keys or env.get("API_KEYS"):
        try:
            api_keys = parse_api_keys(env.get("API_KEYS"))
        except ConfigError as exc:
            problems.append(str(exc))

    embed_dim = _int(env, "EMBED_DIM", 768, problems)
    batch = _int(env, "EMBED_BATCH_SIZE", 50, problems)
    if problems:
        raise ConfigError("Configuration problems (values are never shown):\n  - " + "\n  - ".join(problems)
                          + "\nCopy env.template to .env and fill it in.")

    return Settings(
        mongodb_uri=env["MONGODB_URI"],
        gemini_api_key=env["GEMINI_API_KEY"],
        embed_model=(env.get("EMBED_MODEL") or "gemini-embedding-001").strip(),
        embed_dim=embed_dim,
        embed_batch_size=batch,
        db_name=(env.get("DB_NAME") or "enterprise_ai").strip(),
        collection_name=(env.get("COLLECTION_NAME") or "documents").strip(),
        index_name=(env.get("INDEX_NAME") or "vector_index").strip(),
        api_keys=api_keys,
    )
