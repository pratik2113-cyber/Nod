"""Local sentence-transformer embedding initialization."""

from __future__ import annotations

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.embeddings import Embeddings


class EmbeddingService(Embeddings):
    """Create one reusable, normalized sentence-transformer embedding model."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._embeddings: HuggingFaceEmbeddings | None = None

    @property
    def embeddings(self) -> HuggingFaceEmbeddings:
        """Load the embedding model lazily on first ingestion or search."""

        if self._embeddings is None:
            self._embeddings = HuggingFaceEmbeddings(
                model_name=self.model_name,
                encode_kwargs={"normalize_embeddings": True},
            )
        return self._embeddings

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document chunks, loading the local model only when required."""

        return self.embeddings.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query, loading the local model only when required."""

        return self.embeddings.embed_query(text)
