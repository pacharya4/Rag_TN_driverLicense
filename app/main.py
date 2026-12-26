import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from app.core.config import get_settings
from app.api.chat import router as chat_router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("tn_rag.main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    logger.info(
        "Starting TN Driver RAG API (env=%s, qdrant=%s, embed_model=%s, dim=%d)",
        settings.app_env,
        settings.qdrant_url,
        settings.gemini_embedding_model,
        settings.gemini_embedding_dim,
    )
    if not settings.gemini_api_key or settings.gemini_api_key == "your_gemini_api_key_here":
        logger.warning("GEMINI_API_KEY is not set yet; embedding and generation calls will fail.")
    yield
    logger.info("Shutting down TN Driver RAG API.")


app = FastAPI(
    title="Tennessee Driver License RAG API",
    version="0.1.0",
    lifespan=lifespan,
)
app.include_router(chat_router)


@app.get("/health")
async def health_check() -> dict[str, str]:
    settings = get_settings()
    return {
        "status": "ok",
        "qdrant_url": settings.qdrant_url,
        "collection": settings.qdrant_collection,
    }