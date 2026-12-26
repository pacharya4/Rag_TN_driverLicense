import json
import uuid
from pathlib import Path
from qdrant_client import QdrantClient, models
from app.core.config import get_settings

# Fixed namespace for deterministic UUIDv5 generation from our string chunk_id
CHUNK_ID_NAMESPACE = uuid.UUID("7f3b8c2a-9e1d-4b6a-8c5f-1a2b3c4d5e6f")


def chunk_id_to_point_id(chunk_id: str) -> str:
    """Convert a string chunk_id into a deterministic UUID string accepted by Qdrant."""
    return str(uuid.uuid5(CHUNK_ID_NAMESPACE, chunk_id))


def create_qdrant_client(url: str | None = None) -> QdrantClient:
    """Connect to the Qdrant server configured in .env."""
    settings = get_settings()
    return QdrantClient(url=url or settings.qdrant_url)


def ensure_collection(
    client: QdrantClient,
    collection_name: str,
    vector_size: int,
) -> None:
    """Create the collection and payload indexes if they do not already exist."""
    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=vector_size,
                distance=models.Distance.COSINE,
            ),
        )

    # Create payload indexes before upserting so HNSW can build filter-aware edges.
    client.create_payload_index(
        collection_name=collection_name,
        field_name="page_number",
        field_schema=models.PayloadSchemaType.INTEGER,
    )
    client.create_payload_index(
        collection_name=collection_name,
        field_name="section",
        field_schema=models.PayloadSchemaType.KEYWORD,
    )


def run_indexing_pipeline(
    embedded_path: Path = Path("data/processed/embedded_chunks.jsonl"),
    batch_size: int = 64,
) -> int:
    """Load embedded_chunks.jsonl and upsert all points into Qdrant."""
    if not embedded_path.exists():
        raise FileNotFoundError(f"Embedded chunks file not found: {embedded_path}")

    settings = get_settings()
    client = create_qdrant_client(settings.qdrant_url)

    ensure_collection(
        client=client,
        collection_name=settings.qdrant_collection,
        vector_size=settings.gemini_embedding_dim,
    )

    total_upserted = 0
    batch: list[models.PointStruct] = []

    with embedded_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            point = models.PointStruct(
                id=chunk_id_to_point_id(row["chunk_id"]),
                vector=row["embedding"],
                payload={
                    "chunk_id": row["chunk_id"],
                    "page_number": int(row["page_number"]),
                    "section": row.get("section"),
                    "chapter": row.get("chapter"),
                    "chunk_index_on_page": int(row["chunk_index_on_page"]),
                    "token_estimate": int(row["token_estimate"]),
                    "text": row["text"],
                },
            )
            batch.append(point)

            if len(batch) >= batch_size:
                client.upsert(
                    collection_name=settings.qdrant_collection,
                    points=batch,
                    wait=True,
                )
                total_upserted += len(batch)
                batch = []

    if batch:
        client.upsert(
            collection_name=settings.qdrant_collection,
            points=batch,
            wait=True,
        )
        total_upserted += len(batch)

    return total_upserted