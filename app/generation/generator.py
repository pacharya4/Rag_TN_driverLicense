from dataclasses import dataclass
from google import genai
from google.genai import types
from app.core.config import get_settings
from app.ingestion.embedder import create_genai_client
from app.retrieval.retriever import RetrievedChunk

SYSTEM_INSTRUCTION = """You are a precise assistant for the Tennessee Driver License Manual.
Follow these rules strictly:
1. Answer ONLY using facts explicitly stated in the provided Context Sources.
2. Do NOT use outside knowledge, assumptions, or traffic laws from other states.
3. Cite every factual claim inline using the source label and page number, e.g. [Source 1, p. 12].
4. If the provided context does not contain enough information to answer the question, respond:
   "I cannot find the answer to that in the Tennessee Driver License Manual."
5. Keep the answer clear, structured, and faithful to the exact wording of the manual.
"""


@dataclass(frozen=True)
class Citation:
    """Structured source reference mapped back to a retrieved chunk."""

    source_number: int
    chunk_id: str
    page_number: int
    section: str | None
    chapter: str | None
    score: float


@dataclass(frozen=True)
class GeneratedAnswer:
    """LLM answer paired with structured citations and token usage metadata."""

    answer: str
    citations: list[Citation]
    model: str
    prompt_tokens: int | None
    output_tokens: int | None


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks into numbered, page-tagged context blocks."""
    if not chunks:
        return "No relevant sources were retrieved from the manual."

    blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        meta_parts = [f"Source {idx}", f"Page {chunk.page_number}"]
        if chunk.section:
            meta_parts.append(chunk.section)
        if chunk.chapter:
            meta_parts.append(chunk.chapter)
        header = " | ".join(meta_parts)
        blocks.append(f"[{header}]\n{chunk.text}")

    return "\n\n---\n\n".join(blocks)


def build_citations(chunks: list[RetrievedChunk]) -> list[Citation]:
    """Create structured Citation objects matching the numbered context blocks."""
    return [
        Citation(
            source_number=idx,
            chunk_id=chunk.chunk_id,
            page_number=chunk.page_number,
            section=chunk.section,
            chapter=chunk.chapter,
            score=chunk.score,
        )
        for idx, chunk in enumerate(chunks, start=1)
    ]


def generate_answer(
    question: str,
    chunks: list[RetrievedChunk],
    *,
    client: genai.Client | None = None,
    model: str | None = None,
    temperature: float = 0.0,
) -> GeneratedAnswer:
    """Generate a grounded answer with inline citations from retrieved chunks."""
    settings = get_settings()
    active_model = model or settings.gemini_chat_model

    if not chunks:
        return GeneratedAnswer(
            answer="I cannot find the answer to that in the Tennessee Driver License Manual.",
            citations=[],
            model=active_model,
            prompt_tokens=0,
            output_tokens=0,
        )

    active_client = client or create_genai_client()
    context_block = format_context(chunks)
    prompt = (
        f"Context Sources:\n\n{context_block}\n\n"
        f"Question: {question.strip()}\n\n"
        "Answer using only the Context Sources above and include inline citations."
    )

    response = active_client.models.generate_content(
        model=active_model,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=temperature,
        ),
    )

    usage = getattr(response, "usage_metadata", None)
    prompt_tokens = getattr(usage, "prompt_token_count", None) if usage else None
    output_tokens = getattr(usage, "candidates_token_count", None) if usage else None

    return GeneratedAnswer(
        answer=(response.text or "").strip(),
        citations=build_citations(chunks),
        model=active_model,
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
    )