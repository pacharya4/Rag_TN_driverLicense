import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class CleanedPage:
    """Cleaned text plus structural metadata preserved for downstream chunking."""

    page_number: int          # 1-based PDF page index (matches viewer)
    section: str | None       # e.g., "Section A", "Section B", "Section C"
    chapter: str | None       # e.g., "Chapter 2 Applying For Your License"
    text: str


# Matches "Section A", "Section B", "Section C" headers
SECTION_RE = re.compile(r"^\s*(Section\s+[A-C])\b", re.IGNORECASE)

# Matches "Chapter 1 ...", "Chapter 2 ...", etc.
CHAPTER_RE = re.compile(r"^\s*(Chapter\s+\d+\b[^\n]{0,80})", re.IGNORECASE)

# Matches standalone page numbers or Roman numerals on their own line
STANDALONE_PAGE_NUM_RE = re.compile(r"^\s*(?:\d{1,3}|[ivxlcdm]{1,5})\s*$", re.IGNORECASE)


def find_repeated_lines(
    raw_pages: list[dict],
    min_page_fraction: float = 0.25,
) -> set[str]:
    """Identify header/footer lines that repeat across many pages."""
    line_counts: Counter[str] = Counter()

    for page in raw_pages:
        # Check only unique normalized lines per page so intra-page repetition doesn't inflate counts
        unique_lines = {
            line.strip()
            for line in page["text"].splitlines()
            if 3 <= len(line.strip()) <= 100
        }
        line_counts.update(unique_lines)

    threshold = max(3, int(len(raw_pages) * min_page_fraction))
    return {line for line, count in line_counts.items() if count >= threshold}


def normalize_text(text: str, repeated_lines: set[str]) -> str:
    """Remove boilerplate lines, repair line-break hyphenation, and collapse whitespace."""
    # 1. Normalize line endings and unicode non-breaking spaces
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")

    kept_lines: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            kept_lines.append("")
            continue
        if stripped in repeated_lines:
            continue
        if STANDALONE_PAGE_NUM_RE.match(stripped):
            continue
        kept_lines.append(stripped)

    cleaned = "\n".join(kept_lines)

    # 2. Repair hyphenated words split across line breaks (e.g., "licens-\ning" -> "licensing")
    cleaned = re.sub(r"([A-Za-z])-\n([A-Za-z])", r"\1\2", cleaned)

    # 3. Collapse 3+ consecutive newlines down to a paragraph break (2 newlines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

    # 4. Collapse multiple spaces/tabs inside lines
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)

    return cleaned.strip()


def clean_pages(raw_pages: list[dict]) -> list[CleanedPage]:
    """Clean all pages and carry forward the active section/chapter metadata."""
    repeated_lines = find_repeated_lines(raw_pages)

    current_section: str | None = None
    current_chapter: str | None = None
    cleaned_pages: list[CleanedPage] = []

    for page in raw_pages:
        page_num = int(page["page_number"])
        cleaned_text = normalize_text(page["text"], repeated_lines)

        # Skip pages that are completely empty after cleaning (e.g., blank dividers)
        if not cleaned_text:
            continue

        # Update running section/chapter when a new header appears on this page
        for line in cleaned_text.splitlines():
            sec_match = SECTION_RE.match(line)
            if sec_match:
                current_section = sec_match.group(1).title()
            chap_match = CHAPTER_RE.match(line)
            if chap_match:
                current_chapter = chap_match.group(1).strip()

        cleaned_pages.append(
            CleanedPage(
                page_number=page_num,
                section=current_section,
                chapter=current_chapter,
                text=cleaned_text,
            )
        )

    return cleaned_pages


def run_cleaning_pipeline(
    input_path: Path = Path("data/processed/raw_pages.jsonl"),
    output_path: Path = Path("data/processed/cleaned_pages.jsonl"),
) -> list[CleanedPage]:
    """Load raw_pages.jsonl, clean all pages, and write cleaned_pages.jsonl."""
    raw_pages: list[dict] = []
    with input_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                raw_pages.append(json.loads(line))

    cleaned = clean_pages(raw_pages)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for page in cleaned:
            handle.write(json.dumps(asdict(page), ensure_ascii=False) + "\n")

    return cleaned