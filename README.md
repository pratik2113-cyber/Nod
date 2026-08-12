# Nod

**Your Intelligent Document Assistant**

Nod is a local, document-grounded RAG chatbot. Upload one or more PDFs, then ask questions about their contents. Answers are generated only when relevant retrieved text is available; otherwise Nod returns the configured no-answer response.

## Features

- Multi-PDF drag-and-drop upload with duplicate detection
- PDF extraction, chunking, sentence-transformer embeddings, and persistent FAISS storage
- Gemini by default, with optional OpenAI support
- Source citations with page numbers, response/search timing, and document statistics
- Configurable temperature, retrieval count, chunk size, and overlap
- Persistent document registry/vector index, chat history download, and dark/light mode
- Responsive FastAPI + vanilla HTML, CSS, and JavaScript interface

## Quick start

1. Create and activate a virtual environment (Python 3.12+ recommended).

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Install dependencies.

   ```powershell
   pip install -r requirements.txt
   ```

3. Copy `.env.example` to `.env` and set `GEMINI_API_KEY`.

   ```powershell
   Copy-Item .env.example .env
   ```

4. Run the application.

   ```powershell
   python run.py
   ```

5. Open [http://127.0.0.1:8000](http://127.0.0.1:8000).

The first indexing or search operation downloads the selected sentence-transformer embedding model if it is not already cached. The FAISS index and document registry are saved in `vectorstore/`, so they reload on future starts.

## API

| Method | Route | Purpose |
| --- | --- | --- |
| `POST` | `/upload` | Upload one or more PDF files (`files`, `chunk_size`, `chunk_overlap`) |
| `POST` | `/chat` | Ask a document-grounded question |
| `GET` | `/documents` | List uploaded document metadata |
| `DELETE` | `/documents/{id}` | Remove a document and rebuild the index |
| `POST` | `/clear` | Remove all documents and vector data |
| `GET` | `/health` | Check service/index readiness |

## Notes

- Keep `uploads/` and `vectorstore/` private; they contain the uploaded PDFs and derived search index.
- A source is considered relevant only when its semantic-distance score passes the application threshold. This guard deliberately favors a no-answer response over an unsupported answer.
- To use OpenAI, set `AI_PROVIDER=openai`, `OPENAI_API_KEY`, and optionally `OPENAI_MODEL` in `.env`.
