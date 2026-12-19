from logging.config import fileConfig
import os
from pathlib import Path
import sys

from alembic import context
from sqlalchemy import create_engine, pool

# Ensure backend project root is importable when invoking alembic from any working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings, normalize_database_url  # noqa: E402
from app.database import Base  # noqa: E402
import app.models  # noqa: E401, E402 - register all ORM models on Base.metadata

# Alembic Config object providing access to values within alembic.ini.
config = context.config

# Configure Python logging from alembic.ini when present.
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# Target metadata for `alembic revision --autogenerate`.
target_metadata = Base.metadata


def get_database_url() -> str:
    """Resolve and normalize DATABASE_URL from env or app settings.

    Returns the SQLAlchemy URL directly instead of storing it in `config`
    to prevent configparser interpolation errors when passwords contain `%`.
    """
    raw_url = os.getenv("DATABASE_URL") or get_settings().database_url
    if not raw_url:
        raise RuntimeError(
            "DATABASE_URL is not configured. Set DATABASE_URL in your environment or .env file."
        )
    return normalize_database_url(raw_url)


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode (SQL script generation without a live DB connection)."""
    url = get_database_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
        compare_server_default=True,
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode using a sync SQLAlchemy engine with NullPool."""
    url = get_database_url()
    connectable = create_engine(
        url,
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            compare_type=True,
            compare_server_default=True,
        )

        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
