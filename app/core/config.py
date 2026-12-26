from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = Field(default="dev")
    gemini_api_key: str = Field(default="")
    gemini_chat_model: str = Field(default="gemini-2.5-flash")
    gemini_embedding_model: str = Field(default="gemini-embedding-001")
    gemini_embedding_dim: int = Field(default=1536, ge=128, le=3072)

    qdrant_url: str = Field(default="http://localhost:6333")
    qdrant_collection: str = Field(default="tn_driver_manual")

    chunk_size_tokens: int = Field(default=500, ge=100, le=4000)
    chunk_overlap_tokens: int = Field(default=75, ge=0, le=1000)
    top_k: int = Field(default=5, ge=1, le=20)


@lru_cache
def get_settings() -> Settings:
    return Settings()