from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


def normalize_database_url(url: str) -> str:
    """Normalize PostgreSQL URLs to use the psycopg v3 SQLAlchemy driver."""
    if url.startswith("postgresql+psycopg://"):
        return url
    if url.startswith("postgresql://"):
        return url.replace("postgresql://", "postgresql+psycopg://", 1)
    if url.startswith("postgres://"):
        return url.replace("postgres://", "postgresql+psycopg://", 1)
    return url


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_base_url: str = "http://host.docker.internal:11434/v1"
    llm_api_key: str = "ollama"
    chat_model: str = "medgemma2:e4b"
    embedding_model: str = "bge-m3"
    database_url: str = "postgresql://postgres:postgres@localhost:5432/ragdb"
    chunk_size: int = 800
    chunk_overlap: int = 150
    embedding_dim: int = 1024
    db_init_retries: int = 5
    db_init_retry_delay: float = 2.0
    jwt_secret_key: str = "medgemma2-dev-jwt-secret-change-in-production"
    jwt_expire_minutes: int = 1440
    auto_seed_demo: bool = True

    @property
    def normalized_database_url(self) -> str:
        return normalize_database_url(self.database_url)


@lru_cache
def get_settings() -> Settings:
    return Settings()
