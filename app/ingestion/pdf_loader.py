from dataclasses import dataclass
from pathlib import Path
import fitz
import pymupdf  # PyMuPDF


@dataclass(frozen=True)
class RawPage:
    """Raw text extracted from a single PDF page."""

    page_number: int
    text: str


def load_pdf_pages(pdf_path: Path) -> list[RawPage]:
    """Extract text page-by-page from a PDF using 1-based page numbers."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found at: {pdf_path}")

    pages: list[RawPage] = []
    with fitz.open(pdf_path) as doc:
        for index, page in enumerate(doc, start=1):
            text = page.get_text("text") or ""
            pages.append(RawPage(page_number=index, text=text))

    return pages