import logging
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from app.generation.pipeline import run_rag_pipeline

logger = logging.getLogger("tn_rag.api.chat")
router = APIRouter(prefix="/api", tags=["chat"])


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    score_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    section: str | None = Field(default=None)
    min_page: int | None = Field(default=None, ge=1)
    max_page: int | None = Field(default=None, ge=1)


class CitationResponse(BaseModel):
    source_number: int
    chunk_id: str
    page_number: int
    section: str | None = None
    chapter: str | None = None
    score: float


class ChunkResponse(BaseModel):
    chunk_id: str
    page_number: int
    section: str | None = None
    chapter: str | None = None
    text: str
    score: float


class ChatResponse(BaseModel):
    question: str
    answer: str
    model: str
    latency_ms: float
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    citations: list[CitationResponse] = Field(default_factory=list)
    retrieved_chunks: list[ChunkResponse] = Field(default_factory=list)


@router.post("/chat", response_model=ChatResponse)
async def chat_endpoint(payload: ChatRequest) -> ChatResponse:
    """Answer a question grounded in the Tennessee Driver License Manual."""
    if payload.min_page and payload.max_page and payload.min_page > payload.max_page:
        raise HTTPException(
            status_code=400,
            detail="min_page cannot be greater than max_page.",
        )

    try:
        result = run_rag_pipeline(
            payload.question,
            top_k=payload.top_k,
            score_threshold=payload.score_threshold,
            section=payload.section,
            min_page=payload.min_page,
            max_page=payload.max_page,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("RAG pipeline failed for question=%r", payload.question)
        raise HTTPException(
            status_code=500,
            detail="Failed to process your question. Check server logs.",
        ) from exc

    return ChatResponse(
        question=result.question,
        answer=result.answer.answer,
        model=result.answer.model,
        latency_ms=result.latency_ms,
        prompt_tokens=result.answer.prompt_tokens,
        output_tokens=result.answer.output_tokens,
        citations=[
            CitationResponse(
                source_number=c.source_number,
                chunk_id=c.chunk_id,
                page_number=c.page_number,
                section=c.section,
                chapter=c.chapter,
                score=c.score,
            )
            for c in result.answer.citations
        ],
        retrieved_chunks=[
            ChunkResponse(
                chunk_id=ch.chunk_id,
                page_number=ch.page_number,
                section=ch.section,
                chapter=ch.chapter,
                text=ch.text,
                score=ch.score,
            )
            for ch in result.retrieved_chunks
        ],
    )