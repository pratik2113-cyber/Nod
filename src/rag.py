"""Orchestrates PDF ingestion, retrieval, and strictly grounded responses."""

from __future__ import annotations

import time
import threading
import uuid
from pathlib import Path
from typing import Any

from src.embeddings import EmbeddingService
from src.llm import LLMConfigurationError, LLMFactory
from src.logger import get_logger
from src.pdf_loader import PDFProcessor
from src.prompts import NO_ANSWER, RAG_PROMPT
from src.utils import DocumentRegistry, Settings, safe_filename, sha256_bytes, utc_now
from src.vector_store import VectorStoreManager


logger = get_logger(__name__)


class RAGError(RuntimeError):
    """A safe message intended for an API client."""


class RAGService:
    """Persistent document RAG service used by all API routes."""

    # Embeddings are normalized, so squared L2 distance below this is a conservative match.
    RELEVANCE_DISTANCE_THRESHOLD = 1.30

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.processor = PDFProcessor()
        self.embedding_service = EmbeddingService(settings.embedding_model)
        self.registry = DocumentRegistry(settings.vectorstore_dir / "documents.json")
        self.vector_store = VectorStoreManager(
            settings.vectorstore_dir, self.embedding_service
        )
        self.llm_factory = LLMFactory(settings)
        self._ingestion_lock = threading.RLock()

    @property
    def ready(self) -> bool:
        """Report whether a searchable vector index is available."""

        return self.vector_store.ready

    def initialize(self) -> None:
        """Create persistence folders and restore metadata/index from a previous run."""

        self.settings.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.settings.vectorstore_dir.mkdir(parents=True, exist_ok=True)
        self.settings.log_dir.mkdir(parents=True, exist_ok=True)
        self.registry.load()
        try:
            self.vector_store.load()
        except Exception:
            logger.exception("Could not load the previous FAISS index; it will be rebuilt on change.")
            self.vector_store.clear()

    def ingest_upload(
        self, filename: str, content: bytes, chunk_size: int, chunk_overlap: int
    ) -> dict[str, Any]:
        """Atomically validate and add one uploaded PDF to the index and registry."""

        with self._ingestion_lock:
            return self._ingest_upload(filename, content, chunk_size, chunk_overlap)

    def _ingest_upload(
        self, filename: str, content: bytes, chunk_size: int, chunk_overlap: int
    ) -> dict[str, Any]:
        """Run a single upload while the duplicate check and registry update are locked."""

        clean_name = safe_filename(filename)
        logger.info("Ingestion started: filename=%s bytes=%d", clean_name, len(content))
        if not clean_name.lower().endswith(".pdf"):
            raise RAGError("Only PDF files are supported.")
        if not content:
            raise RAGError("The selected file is empty.")
        if len(content) > self.settings.max_upload_bytes:
            raise RAGError(f"Files must be smaller than {self.settings.max_upload_mb} MB.")
        if not content.lstrip().startswith(b"%PDF"):
            raise RAGError("The selected file is not a valid PDF.")

        checksum = sha256_bytes(content)
        existing = self.registry.find_by_hash(checksum)
        if existing:
            logger.info("Ingestion skipped duplicate: filename=%s", clean_name)
            return {
                "filename": clean_name,
                "status": "duplicate",
                "message": f"Already uploaded as {existing['filename']}.",
                "document": existing,
            }

        document_id = str(uuid.uuid4())
        storage_name = f"{document_id}.pdf"
        storage_path = self.settings.uploads_dir / storage_name
        try:
            storage_path.write_bytes(content)
            logger.info("PDF saved for ingestion: filename=%s", clean_name)
            chunks, pages = self.processor.load_and_split(
                storage_path, document_id, clean_name, chunk_size, chunk_overlap
            )
            logger.info(
                "PDF extracted: filename=%s pages=%d chunks=%d",
                clean_name,
                pages,
                len(chunks),
            )
            self.vector_store.add_documents(chunks)
            record = {
                "id": document_id,
                "filename": clean_name,
                "storage_name": storage_name,
                "sha256": checksum,
                "size_bytes": len(content),
                "pages": pages,
                "chunks": len(chunks),
                "chunk_size": chunk_size,
                "chunk_overlap": chunk_overlap,
                "created_at": utc_now(),
            }
            self.registry.add(record)
            logger.info("Ingestion completed: filename=%s chunks=%d", clean_name, len(chunks))
            return {"filename": clean_name, "status": "added", "document": record}
        except ValueError as exc:
            storage_path.unlink(missing_ok=True)
            raise RAGError(str(exc)) from exc
        except Exception as exc:
            storage_path.unlink(missing_ok=True)
            logger.exception("Failed to ingest %s", clean_name)
            raise RAGError("Nod could not process this PDF.") from exc

    def list_documents(self) -> list[dict[str, Any]]:
        """Return public document metadata."""

        return self.registry.list()

    def delete_document(self, document_id: str) -> None:
        """Remove one PDF and rebuild the index from all remaining PDFs."""

        record = self.registry.get(document_id)
        if record is None:
            raise RAGError("Document not found.")
        self.registry.remove(document_id)
        (self.settings.uploads_dir / record["storage_name"]).unlink(missing_ok=True)
        self._rebuild_index()
        logger.info("Removed %s", record["filename"])

    def clear_documents(self) -> None:
        """Remove all documents, registry state, and local vectors."""

        for record in self.registry.all():
            (self.settings.uploads_dir / record["storage_name"]).unlink(missing_ok=True)
        self.registry.clear()
        self.vector_store.clear()
        logger.info("Cleared every document and vector index")

    def answer(self, question: str, temperature: float, top_k: int) -> dict[str, Any]:
        """Retrieve relevant chunks and produce a grounded LLM answer with citations."""

        if not question:
            raise RAGError("Ask a question about your uploaded documents.")
        if not self.vector_store.ready:
            logger.info("Chat skipped: no searchable document index")
            return self._no_answer(search_ms=0.0)

        logger.info("Chat retrieval started: question_length=%d top_k=%d", len(question), top_k)
        search_started = time.perf_counter()
        matches = self.vector_store.search_with_scores(question, top_k)
        search_ms = round((time.perf_counter() - search_started) * 1_000, 1)
        relevant = [
            (document, float(score))
            for document, score in matches
            if float(score) <= self.RELEVANCE_DISTANCE_THRESHOLD
        ]
        logger.info(
            "Chat retrieval completed: matches=%d relevant=%d search_ms=%.1f",
            len(matches),
            len(relevant),
            search_ms,
        )
        if not relevant:
            return self._no_answer(search_ms=search_ms)

        context = self._build_context(relevant)
        try:
            model = self.llm_factory.create(temperature)
            generation_started = time.perf_counter()
            response = model.invoke(RAG_PROMPT.format_messages(context=context, question=question))
            response_ms = round((time.perf_counter() - generation_started) * 1_000, 1)
        except LLMConfigurationError as exc:
            logger.warning("Gemini configuration error: %s", exc)
            raise RAGError(str(exc)) from exc
        except Exception as exc:
            logger.exception("Chat generation failed")
            raise RAGError(self.llm_factory.describe_request_error(exc)) from exc

        answer = self._response_text(response.content).strip() or NO_ANSWER
        citations = self._citations(relevant)
        logger.info("Chat generation completed: response_ms=%.1f citations=%d", response_ms, len(citations))
        return {
            "answer": answer,
            "citations": citations,
            "search_ms": search_ms,
            "response_ms": response_ms,
            "grounded": answer != NO_ANSWER,
        }

    def _rebuild_index(self) -> None:
        """Regenerate vectors using each remaining document's original chunk settings."""

        all_chunks = []
        valid_records = []
        for record in self.registry.all():
            path = self.settings.uploads_dir / record["storage_name"]
            if not path.exists():
                logger.warning("Skipping missing upload during index rebuild: %s", record["filename"])
                continue
            try:
                chunks, _ = self.processor.load_and_split(
                    path,
                    record["id"],
                    record["filename"],
                    int(record.get("chunk_size", 900)),
                    int(record.get("chunk_overlap", 160)),
                )
                all_chunks.extend(chunks)
                valid_records.append(record)
            except Exception:
                logger.exception("Skipping unreadable PDF during index rebuild: %s", record["filename"])

        if len(valid_records) != len(self.registry.all()):
            self.registry.clear()
            for record in valid_records:
                self.registry.add(record)
        self.vector_store.replace_all(all_chunks)

    @staticmethod
    def _build_context(matches: list[tuple[Any, float]]) -> str:
        """Format unambiguous source-labelled chunks for the prompt."""

        blocks = []
        for index, (document, _score) in enumerate(matches, start=1):
            metadata = document.metadata
            blocks.append(
                f"[Context {index} | Source: {metadata.get('filename', 'Unknown')} | "
                f"Page: {metadata.get('page', 'unknown')}]\n{document.page_content.strip()}"
            )
        return "\n\n---\n\n".join(blocks)

    @staticmethod
    def _citations(matches: list[tuple[Any, float]]) -> list[dict[str, Any]]:
        """Create deduplicated citations for the UI."""

        seen: set[tuple[str, int]] = set()
        citations = []
        for document, score in matches:
            filename = str(document.metadata.get("filename", "Unknown document"))
            page = int(document.metadata.get("page", 0))
            key = (filename, page)
            if key not in seen:
                seen.add(key)
                citations.append(
                    {"filename": filename, "page": page, "score": round(float(score), 3)}
                )
        return citations

    @staticmethod
    def _response_text(content: Any) -> str:
        """Normalize LangChain provider content into plain display text."""

        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "".join(
                part.get("text", "") if isinstance(part, dict) else str(part) for part in content
            )
        return str(content)

    @staticmethod
    def _no_answer(search_ms: float) -> dict[str, Any]:
        """Return the required response for missing documents or context."""

        return {
            "answer": NO_ANSWER,
            "citations": [],
            "search_ms": search_ms,
            "response_ms": 0.0,
            "grounded": False,
        }
