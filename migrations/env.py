"""Alembic environment: plain-SQL migrations (no ORM models), connection URL from rag.config."""
from logging.config import fileConfig

from alembic import context
from sqlalchemy import create_engine

from rag import config

if context.config.config_file_name:
    fileConfig(context.config.config_file_name)


def _url() -> str:
    if not config.DATABASE_URL:
        raise SystemExit("DATABASE_URL missing — set it in .env")
    # SQLAlchemy needs the driver in the URL; psycopg 3 is the one already installed
    return config.DATABASE_URL.replace("postgresql://", "postgresql+psycopg://", 1)


if context.is_offline_mode():  # `alembic upgrade head --sql` prints the SQL instead of running it
    context.configure(url=_url(), literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()
else:
    with create_engine(_url()).connect() as connection:
        context.configure(connection=connection)
        with context.begin_transaction():
            context.run_migrations()
