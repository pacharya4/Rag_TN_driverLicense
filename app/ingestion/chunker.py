import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from app.core.config import get_settings


@dataclass(frozen=True)
class DocumentChunk:
    """A retrievable passage with source metadata for citations and filtering."""

    chunk_id: str
    page_number: int
    section: str | None
    chapter: str | None
    chunk_index_on_page: int
    token_estimate: int
    text: str


def estimate_tokens(text: str) -> int:
    """Approximate token count (~4 chars/token for English prose) without external tokenizers."""
    return max(1, (len(text) + 3) // 4)


def _split_oversized_block(block: str, max_chars: int) -> list[str]:
    """Split a single paragraph/line that exceeds max_chars along word boundaries."""
    words = block.split()
    if not words:
        return []

    parts: list[str] = []
    current: list[str] = []
    current_len = 0

    for word in words:
        word_len = len(word) + (1 if current else 0)
        if current and current_len + word_len > max_chars:
            parts.append(" ".join(current))
            current = [word]
            current_len = len(word)
        else:
            current.append(word)
            current_len += word_len

    if current:
        parts.append(" ".join(current))
    return parts


def split_text_recursive(
    text: str,
    chunk_size_tokens: int = 500,
    overlap_tokens: int = 75,
) -> list[str]:
    """Recursively group paragraphs/lines into chunks with character-approximated overlap."""
    text = text.strip()
    if not text:
        return []

    max_chars = max(200, chunk_size_tokens * 4)
    overlap_chars = max(0, min(overlap_tokens * 4, max_chars // 2))

    # Build atomic units from paragraphs, falling back to lines/words if oversized.
    units: list[str] = []
    for para in text.split("\n\n"):
        para = para.strip()
        if not para:
            continue
        if len(para) <= max_chars:
            units.append(para)
        else:
            for line in para.splitlines():
                line = line.strip()
                if not line:
                    continue
                if len(line) <= max_chars:
                    units.append(line)
                else:
                    units.extend(_split_oversized_block(line, max_chars))

    chunks: list[str] = []
    current_parts: list[str] = []
    current_len = 0

    for unit in units:
        sep_len = 2 if current_parts else 0
        if current_parts and current_len + sep_len + len(unit) > max_chars:
            chunk_text = "\n\n".join(current_parts)
            chunks.append(chunk_text)

            # Carry trailing overlap from the end of the previous chunk.
            if overlap_chars > 0:
                tail = chunk_text[-overlap_chars:].strip()
                current_parts = [tail] if tail else []
                current_len = len(tail) if tail else 0
            else:
                current_parts = []
                current_len = 0

        sep_len = 2 if current_parts else 0
        current_parts.append(unit)
        current_len += sep_len + len(unit)

    if current_parts:
        chunks.append("\n\n".join(current_parts))

    return chunks


def make_chunk_id(page_number: int, chunk_index: int, text: str) -> str:
    """Deterministic ID so re-ingestion upserts cleanly instead of duplicating vectors."""
    digest = hashlib.sha256(f"{page_number}:{chunk_index}:{text}".encode("utf-8")).hexdigest()[:16]
    return f"p{page_number}_c{chunk_index}_{digest}"


def chunk_cleaned_pages(
    cleaned_pages: list[dict],
    chunk_size_tokens: int | None = None,
    overlap_tokens: int | None = None,
) -> list[DocumentChunk]:
    """Convert cleaned pages into metadata-rich DocumentChunk objects."""
    settings = get_settings()
    size = chunk_size_tokens if chunk_size_tokens is not None else settings.chunk_size_tokens
    overlap = overlap_tokens if overlap_tokens is not None else settings.chunk_overlap_tokens

    chunks: list[DocumentChunk] = []
    for page in cleaned_pages:
        page_num = int(page["page_number"])
        section = page.get("section")
        chapter = page.get("chapter")
        parts = split_text_recursive(
            page["text"],
            chunk_size_tokens=size,
            overlap_tokens=overlap,
        )
        for idx, part in enumerate(parts):
            chunks.append(
                DocumentChunk(
                    chunk_id=make_chunk_id(page_num, idx, part),
                    page_number=page_num,
                    section=section,
                    chapter=chapter,
                    chunk_index_on_page=idx,
                    token_estimate=estimate_tokens(part),
                    text=part,
                )
            )
    return chunks


def run_chunking_pipeline(
    input_path: Path = Path("data/processed/cleaned_pages.jsonl"),
    output_path: Path = Path("data/processed/chunks.jsonl"),
) -> list[DocumentChunk]:
    """Load cleaned_pages.jsonl, create chunks, and save chunks.jsonl."""
    cleaned_pages: list[dict] = []
    with input_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                cleaned_pages.append(json.loads(line))

    chunks = chunk_cleaned_pages(cleaned_pages)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")

    return chunks