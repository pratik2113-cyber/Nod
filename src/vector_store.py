"""Persistent FAISS vector-store management."""

from __future__ import annotations

import shutil
import threading
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings


class VectorStoreManager:
    """Maintain a locally persisted FAISS index with safe mutation boundaries."""

    def __init__(self, storage_dir: Path, embeddings: Embeddings) -> None:
        self.storage_dir = storage_dir
        self.embeddings = embeddings
        self.store: FAISS | None = None
        self._lock = threading.RLock()

    @property
    def ready(self) -> bool:
        """Whether an in-memory index contains searchable documents."""

        return self.store is not None

    def load(self) -> None:
        """Load a saved local FAISS index when both index files exist."""

        with self._lock:
            index_file = self.storage_dir / "index.faiss"
            metadata_file = self.storage_dir / "index.pkl"
            if index_file.exists() and metadata_file.exists():
                self.store = FAISS.load_local(
                    str(self.storage_dir),
                    self.embeddings,
                    allow_dangerous_deserialization=True,
                )

    def add_documents(self, documents: list[Document]) -> None:
        """Add chunks to the index and save it to disk."""

        with self._lock:
            if self.store is None:
                self.store = FAISS.from_documents(documents, self.embeddings)
            else:
                self.store.add_documents(documents)
            self._save()

    def replace_all(self, documents: list[Document]) -> None:
        """Replace the index from a clean complete set of chunks."""

        with self._lock:
            self._remove_index_files()
            self.store = FAISS.from_documents(documents, self.embeddings) if documents else None
            if self.store is not None:
                self._save()

    def search_with_scores(self, query: str, top_k: int) -> list[tuple[Document, float]]:
        """Return nearest chunks with normalized-embedding L2 distances."""

        with self._lock:
            if self.store is None:
                return []
            return self.store.similarity_search_with_score(query, k=top_k)

    def clear(self) -> None:
        """Drop the loaded index and all persisted index artifacts."""

        with self._lock:
            self.store = None
            self._remove_index_files()

    def _save(self) -> None:
        """Persist the loaded FAISS index."""

        self.storage_dir.mkdir(parents=True, exist_ok=True)
        if self.store is not None:
            self.store.save_local(str(self.storage_dir))

    def _remove_index_files(self) -> None:
        """Remove only generated FAISS index contents, retaining the directory."""

        if not self.storage_dir.exists():
            return
        for item in self.storage_dir.iterdir():
            if item.name in {"index.faiss", "index.pkl"}:
                item.unlink(missing_ok=True)
            elif item.is_dir() and item.name == "index":
                shutil.rmtree(item, ignore_errors=True)
