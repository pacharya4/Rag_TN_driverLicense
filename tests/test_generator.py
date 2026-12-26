from app.generation.generator import build_citations, format_context, generate_answer
from app.retrieval.retriever import RetrievedChunk


def test_format_context_includes_source_labels_and_pages() -> None:
    chunks = [
        RetrievedChunk(
            chunk_id="p12_c0_abc",
            page_number=12,
            section="Section A",
            chapter="Chapter 2 Permits",
            text="A learner permit requires being at least 15 years old.",
            score=0.89,
        )
    ]
    ctx = format_context(chunks)
    assert "[Source 1 | Page 12 | Section A | Chapter 2 Permits]" in ctx
    assert "at least 15 years old" in ctx

    cites = build_citations(chunks)
    assert len(cites) == 1
    assert cites[0].source_number == 1
    assert cites[0].page_number == 12


def test_generate_answer_abstains_without_chunks() -> None:
    result = generate_answer("What is the boiling point of water?", [])
    assert "cannot find the answer" in result.answer.lower()
    assert result.citations == []