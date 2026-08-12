"""FastAPI entry point for the Nod document-grounded chatbot."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from src.logger import get_logger, setup_logging
from src.rag import RAGError, RAGService
from src.utils import Settings


settings = Settings()
setup_logging(settings.log_dir, settings.log_level)
logger = get_logger(__name__)


class ChatRequest(BaseModel):
    """Payload accepted by the document chat endpoint."""

    message: str = Field(min_length=1, max_length=5_000)
    temperature: float = Field(default=0.1, ge=0.0, le=1.0)
    top_k: int = Field(default=4, ge=1, le=10)


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Create persistent services once and load an existing local index."""

    application.state.rag_service = RAGService(settings)
    application.state.rag_service.initialize()
    logger.info("Nod started; vector index ready=%s", application.state.rag_service.ready)
    yield
    logger.info("Nod stopped")


app = FastAPI(
    title="Nod",
    description="A document-grounded RAG chatbot.",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type"],
)
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")


def service(request: Request) -> RAGService:
    """Return the app-scoped RAG service."""

    return request.app.state.rag_service


@app.exception_handler(RequestValidationError)
async def request_validation_error(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Explain malformed multipart upload requests in actionable terms."""

    if request.url.path == "/upload":
        logger.warning("Invalid upload request: %s", exc.errors())
        return JSONResponse(
            status_code=422,
            content={
                "detail": (
                    "Upload request must use multipart/form-data and include at least one "
                    "PDF in the 'files' field."
                )
            },
        )
    return JSONResponse(status_code=422, content={"detail": exc.errors()})


@app.get("/", response_class=HTMLResponse)
async def home(request: Request) -> HTMLResponse:
    """Serve the Nod web interface."""

    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/upload")
async def upload_documents(
    request: Request,
    files: Annotated[
        list[UploadFile], File(alias="files", description="PDF documents to ingest")
    ],
    chunk_size: Annotated[int, Form()] = 900,
    chunk_overlap: Annotated[int, Form()] = 160,
) -> dict:
    """Validate, ingest, embed, and persist uploaded PDFs."""

    content_type = request.headers.get("content-type", "")
    if not content_type.lower().startswith("multipart/form-data"):
        raise HTTPException(
            status_code=415,
            detail="Upload request must use multipart/form-data. Do not set the Content-Type header manually.",
        )
    if not files:
        raise HTTPException(status_code=400, detail="Select at least one PDF file.")
    if not 300 <= chunk_size <= 2_000:
        raise HTTPException(status_code=422, detail="Chunk size must be between 300 and 2000.")
    if not 0 <= chunk_overlap < chunk_size:
        raise HTTPException(status_code=422, detail="Chunk overlap must be smaller than chunk size.")

    logger.info(
        "Upload request received: files=%d chunk_size=%d chunk_overlap=%d",
        len(files),
        chunk_size,
        chunk_overlap,
    )
    results: list[dict] = []
    rag_service = service(request)
    for file in files:
        try:
            logger.info("Upload processing started: filename=%s declared_size=%s", file.filename, file.size)
            if file.size is not None and file.size > settings.max_upload_bytes:
                raise RAGError(f"Files must be smaller than {settings.max_upload_mb} MB.")
            content = await file.read()
            results.append(
                rag_service.ingest_upload(
                    filename=file.filename or "document.pdf",
                    content=content,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )
            )
            logger.info("Upload processing completed: filename=%s", file.filename)
        except RAGError as exc:
            logger.warning("Upload rejected for %s: %s", file.filename, exc)
            results.append({"filename": file.filename, "status": "error", "message": str(exc)})
        except Exception:
            logger.exception("Unexpected upload failure for %s", file.filename)
            results.append(
                {
                    "filename": file.filename,
                    "status": "error",
                    "message": "Nod could not process this PDF.",
                }
            )
        finally:
            await file.close()

    accepted = [
        result for result in results if result["status"] in {"added", "duplicate"}
    ]
    if not accepted:
        logger.warning("Upload request completed without successful files")
        raise HTTPException(status_code=400, detail={"results": results})
    logger.info(
        "Upload request completed: added=%d duplicates=%d total=%d",
        sum(result["status"] == "added" for result in results),
        sum(result["status"] == "duplicate" for result in results),
        len(results),
    )
    return {"results": results, "documents": rag_service.list_documents()}


@app.post("/chat")
async def chat(request: Request, payload: ChatRequest) -> dict:
    """Answer a question using only relevant uploaded-document chunks."""

    try:
        logger.info("Chat request received: question_length=%d top_k=%d", len(payload.message), payload.top_k)
        result = service(request).answer(
            question=payload.message.strip(),
            temperature=payload.temperature,
            top_k=payload.top_k,
        )
        logger.info("Chat request completed: grounded=%s", result["grounded"])
        return result
    except RAGError as exc:
        logger.warning("Chat request could not be completed: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception:
        logger.exception("Unexpected chat failure")
        raise HTTPException(status_code=500, detail="Nod could not generate a response right now.") from None


@app.get("/documents")
async def documents(request: Request) -> dict:
    """List persisted uploaded-document metadata."""

    return {"documents": service(request).list_documents()}


@app.delete("/documents/{document_id}")
async def delete_document(request: Request, document_id: str) -> dict:
    """Delete a document and rebuild the index from the remaining PDFs."""

    try:
        service(request).delete_document(document_id)
    except RAGError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"message": "Document removed.", "documents": service(request).list_documents()}


@app.post("/clear")
async def clear_documents(request: Request) -> dict:
    """Remove every uploaded document and all persisted vector data."""

    service(request).clear_documents()
    return {"message": "All documents and vector data were cleared."}


@app.get("/health")
async def health(request: Request) -> dict:
    """Return a lightweight service health report."""

    rag_service = service(request)
    return {
        "status": "ok",
        "documents": len(rag_service.list_documents()),
        "vector_store_ready": rag_service.ready,
        "provider": settings.ai_provider,
    }
