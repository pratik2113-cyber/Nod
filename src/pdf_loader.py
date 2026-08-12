"""PDF loading and text chunking services."""

from __future__ import annotations

from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


class PDFProcessor:
    """Extract pages from PDFs and turn them into citation-ready chunks."""

    def load_and_split(
        self,
        file_path: Path,
        document_id: str,
        filename: str,
        chunk_size: int,
        chunk_overlap: int,
    ) -> tuple[list[Document], int]:
        """Load a PDF and add Nod metadata to every resulting text chunk."""

        pages = PyPDFLoader(str(file_path)).load()
        if not pages:
            raise ValueError("The PDF does not contain readable pages.")

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        chunks = splitter.split_documents(pages)
        readable_chunks: list[Document] = []
        for chunk_index, chunk in enumerate(chunks):
            if not chunk.page_content.strip():
                continue
            page = int(chunk.metadata.get("page", 0)) + 1
            chunk.metadata.update(
                {
                    "document_id": document_id,
                    "filename": filename,
                    "page": page,
                    "chunk_index": chunk_index,
                }
            )
            readable_chunks.append(chunk)

        if not readable_chunks:
            raise ValueError("No selectable text could be extracted from this PDF.")
        return readable_chunks, len(pages)
