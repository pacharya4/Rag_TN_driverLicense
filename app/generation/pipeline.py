import logging
import time
from dataclasses import dataclass
from qdrant_client import QdrantClient
from app.generation.generator import GeneratedAnswer, generate_answer
from app.retrieval.retriever import RetrievedChunk, retrieve_chunks

logger = logging.getLogger("tn_rag.pipeline")


@dataclass(frozen=True)
class RAGResult:
    """Complete output of an end-to-end RAG run for API responses and evaluation."""

    question: str
    answer: GeneratedAnswer
    retrieved_chunks: list[RetrievedChunk]
    latency_ms: float


def run_rag_pipeline(
    question: str,
    *,
    top_k: int | None = None,
    score_threshold: float | None = None,
    section: str | None = None,
    min_page: int | None = None,
    max_page: int | None = None,
    qdrant_client: QdrantClient | None = None,
) -> RAGResult:
    """Execute the online RAG pipeline: retrieve chunks -> generate grounded answer."""
    start = time.perf_counter()

    chunks = retrieve_chunks(
        question,
        top_k=top_k,
        score_threshold=score_threshold,
        section=section,
        min_page=min_page,
        max_page=max_page,
        qdrant_client=qdrant_client,
    )

    generated = generate_answer(question, chunks)
    latency_ms = round((time.perf_counter() - start) * 1000, 1)

    logger.info(
        "RAG run complete | chunks=%d | latency_ms=%.1f | prompt_tokens=%s | output_tokens=%s",
        len(chunks),
        latency_ms,
        generated.prompt_tokens,
        generated.output_tokens,
    )

    return RAGResult(
        question=question.strip(),
        answer=generated,
        retrieved_chunks=chunks,
        latency_ms=latency_ms,
    )