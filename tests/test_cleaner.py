from app.ingestion.cleaner import clean_pages, find_repeated_lines, normalize_text


def test_find_repeated_lines_detects_boilerplate() -> None:
    pages = [
        {"page_number": i, "text": f"TN Driver Manual\nUnique body on page {i}\n{i}"}
        for i in range(1, 11)
    ]
    repeated = find_repeated_lines(pages, min_page_fraction=0.5)
    assert "TN Driver Manual" in repeated
    assert "Unique body on page 1" not in repeated


def test_normalize_text_repairs_hyphenation_and_strips_page_numbers() -> None:
    raw = "TN Driver Manual\n\nYou must pass a knowl-\nedge test.\n\n\n42\n"
    cleaned = normalize_text(raw, repeated_lines={"TN Driver Manual"})
    assert "TN Driver Manual" not in cleaned
    assert "knowledge test." in cleaned
    assert "\n42" not in cleaned


def test_clean_pages_carries_section_and_chapter_forward() -> None:
    raw_pages = [
        {"page_number": 1, "text": "Section A\nChapter 1 Your License\nIntro text."},
        {"page_number": 2, "text": "Continuation of license classes."},
    ]
    cleaned = clean_pages(raw_pages)
    assert len(cleaned) == 2
    assert cleaned[1].section == "Section A"
    assert cleaned[1].chapter == "Chapter 1 Your License"