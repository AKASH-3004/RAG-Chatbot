"""Initial schema: chunks (vectors + full-text + parent-child) and index_meta.

Revision ID: 0001
Revises:
Create Date: 2026-10-19

IF NOT EXISTS everywhere: databases created before migrations existed (by the old
ingest-time CREATE TABLE) already match this schema and upgrade cleanly.
"""
from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

# The vector column is sized from the configured embedding model, read from the model itself
# (rag.embedder.embedding_dim), so a fresh database always matches EMBED_MODEL. Later model changes
# are handled by ingest (PgVectorStore.resize), not by a migration: whether a resize is needed is a
# state check against the current model, and a migration only ever runs once.
from rag.embedder import embedding_dim

EMBED_DIM = embedding_dim()


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute(f"""
        CREATE TABLE IF NOT EXISTS chunks (
            id             bigserial PRIMARY KEY,
            chunk_id       text UNIQUE NOT NULL,
            source         text NOT NULL,
            content        text NOT NULL,
            embedding      vector({EMBED_DIM}) NOT NULL,
            -- parent_child indexes only: the larger section sent to the LLM when this chunk matches
            parent_id      text,
            parent_content text,
            -- Postgres full-text search vector, kept in sync automatically
            tsv            tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED
        )
    """)
    op.execute("CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (tsv)")
    # HNSW = approximate nearest-neighbour index; vector_cosine_ops matches the <=> operator
    op.execute("CREATE INDEX IF NOT EXISTS chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops)")
    op.execute("CREATE TABLE IF NOT EXISTS index_meta (id int PRIMARY KEY DEFAULT 1, meta jsonb NOT NULL)")


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS index_meta")
    op.execute("DROP TABLE IF EXISTS chunks")
