import json
import time
from dataclasses import dataclass
from pathlib import Path
from google import genai
from google.genai import types
from app.core.config import get_settings


@dataclass(frozen=True)
class EmbeddedChunk:
    """A chunk paired with its dense embedding vector."""

    chunk_id: str
    page_number: int
    section: str | None
    chapter: str | None
    chunk_index_on_page: int
    token_estimate: int
    text: str
    embedding: list[float]


def create_genai_client() -> genai.Client:
    """Create a Gemini client using the configured API key."""
    settings = get_settings()
    if not settings.gemini_api_key or settings.gemini_api_key == "your_gemini_api_key_here":
        raise ValueError("GEMINI_API_KEY is not set in .env")
    return genai.Client(api_key=settings.gemini_api_key)


def embed_texts(
    texts: list[str],
    *,
    client: genai.Client | None = None,
    model: str | None = None,
    output_dimensionality: int | None = None,
    max_retries: int = 3,
) -> list[list[float]]:
    """Embed a batch of strings and return one float vector per input."""
    if not texts:
        return []

    settings = get_settings()
    active_client = client or create_genai_client()
    active_model = model or settings.gemini_embedding_model
    active_dim = output_dimensionality or settings.gemini_embedding_dim

    config = types.EmbedContentConfig(output_dimensionality=active_dim)

    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            response = active_client.models.embed_content(
                model=active_model,
                contents=texts,
                config=config,
            )
            embeddings = [list(item.values) for item in response.embeddings]
            if len(embeddings) != len(texts):
                raise RuntimeError(
                    f"Embedding count mismatch: expected {len(texts)}, got {len(embeddings)}"
                )
            return embeddings
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if attempt == max_retries:
                break
            sleep_seconds = 2 ** (attempt - 1)
            time.sleep(sleep_seconds)

    raise RuntimeError(f"Failed to embed batch after {max_retries} attempts") from last_error


def embed_query(question: str, *, client: genai.Client | None = None) -> list[float]:
    """Embed a single user question using the same model and dimension as ingestion."""
    vectors = embed_texts([question], client=client)
    return vectors[0]


def run_embedding_pipeline(
    chunks_path: Path = Path("data/processed/chunks.jsonl"),
    output_path: Path = Path("data/processed/embedded_chunks.jsonl"),
    batch_size: int = 32,
) -> list[EmbeddedChunk]:
    """Load chunks.jsonl, embed in batches, and write embedded_chunks.jsonl."""
    if not chunks_path.exists():
        raise FileNotFoundError(f"Chunks file not found: {chunks_path}")

    chunks: list[dict] = []
    with chunks_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                chunks.append(json.loads(line))

    client = create_genai_client()
    embedded_records: list[EmbeddedChunk] = []

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as out_handle:
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            vectors = embed_texts([row["text"] for row in batch], client=client)

            for row, vector in zip(batch, vectors, strict=True):
                record = EmbeddedChunk(
                    chunk_id=row["chunk_id"],
                    page_number=int(row["page_number"]),
                    section=row.get("section"),
                    chapter=row.get("chapter"),
                    chunk_index_on_page=int(row["chunk_index_on_page"]),
                    token_estimate=int(row["token_estimate"]),
                    text=row["text"],
                    embedding=vector,
                )
                embedded_records.append(record)
                out_handle.write(json.dumps(record.__dict__, ensure_ascii=False) + "\n")

    return embedded_records