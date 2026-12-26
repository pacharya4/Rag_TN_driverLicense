import json
from pathlib import Path
from app.ingestion.pdf_loader import RawPage


def save_raw_pages(pages: list[RawPage], output_path: Path) -> Path:
    """Write extracted pages as JSONL so downstream steps can inspect and reuse them."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as handle:
        for page in pages:
            record = {
                "page_number": page.page_number,
                "char_count": len(page.text),
                "text": page.text,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    return output_path