from app.ingestion.chunker import chunk_cleaned_pages, split_text_recursive


def test_split_text_recursive_creates_overlap() -> None:
    paragraphs = [f"Paragraph {i} " + ("rule " * 45) for i in range(6)]
    text = "\n\n".join(paragraphs)
    chunks = split_text_recursive(text, chunk_size_tokens=120, overlap_tokens=25)
    assert len(chunks) >= 2
    assert chunks[1][:40] in chunks[0]


def test_chunk_cleaned_pages_preserves_metadata_and_ids() -> None:
    pages = [
        {
            "page_number": 12,
            "section": "Section A",
            "chapter": "Chapter 2 Permits",
            "text": "First paragraph.\n\nSecond paragraph.",
        }
    ]
    chunks_a = chunk_cleaned_pages(pages, chunk_size_tokens=200, overlap_tokens=20)
    chunks_b = chunk_cleaned_pages(pages, chunk_size_tokens=200, overlap_tokens=20)
    assert [c.chunk_id for c in chunks_a] == [c.chunk_id for c in chunks_b]
    assert chunks_a[0].page_number == 12
    assert chunks_a[0].section == "Section A"