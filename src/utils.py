"""Settings, persistence helpers, and file utilities for Nod."""

from __future__ import annotations

import hashlib
import json
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Environment-backed application configuration."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    ai_provider: str = "gemini"
    gemini_api_key: str | None = None
    gemini_model: str | None = None
    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    max_upload_mb: int = 25
    cors_origins: str = "http://localhost:8000,http://127.0.0.1:8000"
    log_level: str = "INFO"
    uploads_dir: Path = Path("uploads")
    vectorstore_dir: Path = Path("vectorstore")
    log_dir: Path = Path("logs")

    @property
    def max_upload_bytes(self) -> int:
        """Return the upload-size limit in bytes."""

        return self.max_upload_mb * 1024 * 1024

    @property
    def allowed_origins(self) -> list[str]:
        """Return configured cross-origin frontend hosts without empty values."""

        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


def utc_now() -> str:
    """Return a stable ISO 8601 UTC timestamp."""

    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(content: bytes) -> str:
    """Return a content checksum used for duplicate detection."""

    return hashlib.sha256(content).hexdigest()


def safe_filename(filename: str) -> str:
    """Return a filesystem-safe, readable version of a supplied filename."""

    name = Path(filename).name.strip() or "document.pdf"
    cleaned = re.sub(r"[^A-Za-z0-9._ -]", "_", name)
    return cleaned[:180]


class DocumentRegistry:
    """Thread-safe JSON registry for uploaded-document metadata."""

    def __init__(self, registry_file: Path) -> None:
        self.registry_file = registry_file
        self._lock = threading.RLock()
        self._documents: list[dict[str, Any]] = []

    def load(self) -> None:
        """Load saved metadata, recovering safely from a malformed registry."""

        with self._lock:
            if not self.registry_file.exists():
                self._documents = []
                return
            try:
                data = json.loads(self.registry_file.read_text(encoding="utf-8"))
                self._documents = data if isinstance(data, list) else []
            except (OSError, json.JSONDecodeError):
                self._documents = []

    def list(self) -> list[dict[str, Any]]:
        """Return copies of persisted records, newest first."""

        with self._lock:
            return [dict(item) for item in reversed(self._documents)]

    def all(self) -> list[dict[str, Any]]:
        """Return copies of persisted records in index-rebuild order."""

        with self._lock:
            return [dict(item) for item in self._documents]

    def find_by_hash(self, checksum: str) -> dict[str, Any] | None:
        """Find a previously ingested file with the same content."""

        with self._lock:
            return next(
                (dict(item) for item in self._documents if item.get("sha256") == checksum),
                None,
            )

    def get(self, document_id: str) -> dict[str, Any] | None:
        """Find a record by its public ID."""

        with self._lock:
            return next(
                (dict(item) for item in self._documents if item.get("id") == document_id),
                None,
            )

    def add(self, record: dict[str, Any]) -> None:
        """Add a document record and atomically persist the registry."""

        with self._lock:
            self._documents.append(record)
            self._persist()

    def remove(self, document_id: str) -> dict[str, Any] | None:
        """Remove and return the matching record, if present."""

        with self._lock:
            for index, record in enumerate(self._documents):
                if record.get("id") == document_id:
                    removed = self._documents.pop(index)
                    self._persist()
                    return removed
            return None

    def clear(self) -> None:
        """Clear all records and persist the empty registry."""

        with self._lock:
            self._documents = []
            self._persist()

    def _persist(self) -> None:
        """Write JSON through a temporary file to avoid partial writes."""

        self.registry_file.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.registry_file.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(self._documents, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        temporary.replace(self.registry_file)
