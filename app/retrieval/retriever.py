from dataclasses import dataclass
from qdrant_client import QdrantClient, models
from app.core.config import get_settings
from app.ingestion.embedder import embed_query
from app.ingestion.indexer import create_qdrant_client


@dataclass(frozen=True)
class RetrievedChunk:
    """A single chunk returned by Qdrant with similarity score and source metadata."""

    chunk_id: str
    page_number: int
    section: str | None
    chapter: str | None
    text: str
    score: float


def build_metadata_filter(
    *,
    section: str | None = None,
    min_page: int | None = None,
    max_page: int | None = None,
) -> models.Filter | None:
    """Build a Qdrant Filter from optional section and page-range constraints."""
    conditions: list[models.Condition] = []

    if section:
        conditions.append(
            models.FieldCondition(
                key="section",
                match=models.MatchValue(value=section),
            )
        )

    if min_page is not None or max_page is not None:
        conditions.append(
            models.FieldCondition(
                key="page_number",
                range=models.Range(
                    gte=min_page,
                    lte=max_page,
                ),
            )
        )

    if not conditions:
        return None

    return models.Filter(must=conditions)


def retrieve_chunks(
    question: str,
    *,
    top_k: int | None = None,
    score_threshold: float | None = None,
    section: str | None = None,
    min_page: int | None = None,
    max_page: int | None = None,
    qdrant_client: QdrantClient | None = None,
) -> list[RetrievedChunk]:
    """Embed a question and retrieve top-K matching chunks from Qdrant."""
    cleaned_question = question.strip()
    if not cleaned_question:
        raise ValueError("Question cannot be empty.")

    settings = get_settings()
    limit = top_k if top_k is not None else settings.top_k
    client = qdrant_client or create_qdrant_client(settings.qdrant_url)

    query_vector = embed_query(cleaned_question)
    query_filter = build_metadata_filter(
        section=section,
        min_page=min_page,
        max_page=max_page,
    )

    response = client.query_points(
        collection_name=settings.qdrant_collection,
        query=query_vector,
        query_filter=query_filter,
        limit=limit,
        score_threshold=score_threshold,
        with_payload=True,
    )

    results: list[RetrievedChunk] = []
    for point in response.points:
        payload = point.payload or {}
        results.append(
            RetrievedChunk(
                chunk_id=str(payload.get("chunk_id", point.id)),
                page_number=int(payload.get("page_number", 0)),
                section=payload.get("section"),
                chapter=payload.get("chapter"),
                text=str(payload.get("text", "")),
                score=float(point.score),
            )
        )

    return results