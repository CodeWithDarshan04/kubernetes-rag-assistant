"""FastAPI server exposing two endpoints: /health and /ask.

Run:  uv run uvicorn src.api.main:app --reload   (dev, auto-reloads on save)
      uv run python -m src.api.main              (uses host/port from src/config.py)
Docs: http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from functools import lru_cache
import time

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from src.config import settings, setup_logging
from src.rag.service import LLMError, RAGService, VectorStoreUnavailable

setup_logging()
logger = logging.getLogger("api")

@asynccontextmanager
async def lifespan(_: FastAPI):
    """Pre-load ChromaDB and the embedding model at startup so the first /ask is fast."""
    if get_rag_service not in app.dependency_overrides:
        try:
            rag = get_rag_service()
            t0 = time.perf_counter()
            count = rag.chunk_count()
            _ = rag.embedder
            elapsed_ms = (time.perf_counter() - t0) * 1000
            logger.info("Warmup complete: %d chunks & embedder loaded in %.0f ms", count, elapsed_ms)
        except VectorStoreUnavailable as exc:
            logger.warning("Warmup skipped (%s)", exc)
        except Exception as exc:
            logger.warning("Warmup failed (%s)", exc.__class__.__name__)
    yield


app = FastAPI(
    title="Kubernetes Docs RAG",
    version="1.0.0",
    description="Grounded Q&A over a curated set of kubernetes.io pages.",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# 1. Request & response shapes (validated automatically by Pydantic)
# ---------------------------------------------------------------------------

class AskRequest(BaseModel):
    question: str = Field(..., description="A question about Kubernetes", examples=["What is a Pod?"])

    @field_validator("question")
    @classmethod
    def check_question(cls, value: str) -> str:
        text = value.strip()
        if not text:
            raise ValueError("Question must not be empty or whitespace.")
        if len(text) > settings.max_question_length:
            raise ValueError(f"Question is too long (max {settings.max_question_length} characters).")
        return text


class Source(BaseModel):
    url: str
    title: str
    section: str
    score: float


class AskResponse(BaseModel):
    answer: str
    refused: bool
    sources: list[Source]
    refusal_reason: str | None = None  # "low_similarity" | "insufficient_context" | None
    top_score: float | None = None


class HealthResponse(BaseModel):
    status: str
    chromadb: str
    indexed_chunks: int
    llm_configured: bool


# ---------------------------------------------------------------------------
# 2. Shared RAGService instance (tests can replace it with a fake)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def get_rag_service() -> RAGService:
    return RAGService()


# ---------------------------------------------------------------------------
# 3. Clean JSON error responses (no stack traces or API keys leaked)
# ---------------------------------------------------------------------------

def make_error(status: int, error: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": error, "message": message})


@app.exception_handler(RequestValidationError)
async def handle_bad_input(_: Request, exc: RequestValidationError) -> JSONResponse:
    messages = []
    for err in exc.errors():
        msg = str(err.get("msg", "Invalid input")).removeprefix("Value error, ")
        parts = [str(p) for p in err.get("loc", []) if p != "body"]
        field = ".".join(parts)
        messages.append(f"{field}: {msg}" if field else msg)
    return make_error(422, "validation_error", "; ".join(messages) or "Invalid request body.")


@app.exception_handler(VectorStoreUnavailable)
async def handle_db_error(_: Request, exc: VectorStoreUnavailable) -> JSONResponse:
    return make_error(503, "vector_store_unavailable", str(exc))


@app.exception_handler(LLMError)
async def handle_llm_error(_: Request, exc: LLMError) -> JSONResponse:
    return make_error(502, "llm_error", str(exc))


@app.exception_handler(Exception)
async def handle_unexpected_error(_: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled error")
    return make_error(500, "internal_error", "An unexpected error occurred.")


# ---------------------------------------------------------------------------
# 4. Routes
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse)
def health(rag: RAGService = Depends(get_rag_service)):
    """Check if ChromaDB is ready, how many chunks exist, and if the API key is set."""
    try:
        count = rag.chunk_count()
    except VectorStoreUnavailable:
        return JSONResponse(
            status_code=503,
            content={
                "status": "unavailable",
                "chromadb": "disconnected",
                "indexed_chunks": 0,
                "llm_configured": bool(settings.gemini_api_key),
            },
        )

    status = "ok" if count > 0 else "empty_index"
    return HealthResponse(
        status=status,
        chromadb="connected",
        indexed_chunks=count,
        llm_configured=bool(settings.gemini_api_key),
    )


@app.post("/ask", response_model=AskResponse)
def ask(body: AskRequest, rag: RAGService = Depends(get_rag_service)):
    """Answer a question using only indexed Kubernetes docs, or refuse."""
    t0 = time.perf_counter()
    result = rag.answer(body.question)
    total_ms = (time.perf_counter() - t0) * 1000
    logger.info(
        "ask total=%.0fms refused=%s reason=%s top=%.3f q=%r",
        total_ms,
        result["refused"],
        result.get("refusal_reason"),
        result.get("top_score") or 0,
        body.question[:80],
    )
    return result


def main() -> None:
    import uvicorn

    uvicorn.run("src.api.main:app", host=settings.api_host, port=settings.api_port)


if __name__ == "__main__":
    main()
