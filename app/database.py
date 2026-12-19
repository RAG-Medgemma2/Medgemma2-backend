from collections.abc import Generator
import logging
import time
from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import get_settings

logger = logging.getLogger(__name__)


class Base(DeclarativeBase):
    pass


def build_engine(database_url: str) -> Engine:
    connect_args = {}
    if database_url.startswith("sqlite"):
        connect_args["check_same_thread"] = False

    engine = create_engine(
        database_url,
        pool_pre_ping=True,
        connect_args=connect_args,
    )

    if database_url.startswith("sqlite"):
        @event.listens_for(engine, "connect")
        def _set_sqlite_pragma(dbapi_connection, _connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return engine


settings = get_settings()
engine = build_engine(settings.normalized_database_url)
SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)


def init_db(target_engine: Engine | None = None, retries: int | None = None, retry_delay: float | None = None) -> None:
    """Ensure pgvector extension (on PostgreSQL) and all ORM tables exist."""
    db_engine = target_engine or engine
    max_attempts = retries if retries is not None else settings.db_init_retries
    delay = retry_delay if retry_delay is not None else settings.db_init_retry_delay

    # Import models so Base.metadata is populated before create_all.
    import app.models  # noqa: F401

    last_error: Exception | None = None
    for attempt in range(1, max(1, max_attempts) + 1):
        try:
            with db_engine.begin() as conn:
                if db_engine.dialect.name == "postgresql":
                    conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
            Base.metadata.create_all(bind=db_engine)
            if db_engine.dialect.name == "postgresql":
                with db_engine.begin() as conn:
                    conn.execute(
                        text(
                            "ALTER TABLE ai_predictions "
                            "ADD COLUMN IF NOT EXISTS confidence_score DOUBLE PRECISION;"
                        )
                    )
            logger.info("Database initialized successfully (dialect=%s).", db_engine.dialect.name)
            return
        except Exception as exc:  # pragma: no cover - startup retry path
            last_error = exc
            logger.warning(
                "Database initialization attempt %d/%d failed: %s",
                attempt,
                max_attempts,
                exc,
            )
            if attempt < max_attempts:
                time.sleep(delay)

    if last_error is not None:
        raise last_error


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
