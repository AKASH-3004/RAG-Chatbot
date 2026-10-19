from functools import lru_cache

import psycopg
from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb

from rag import config


@lru_cache(maxsize=1)
def get_conn() -> psycopg.Connection:
    if not config.DATABASE_URL:
        raise SystemExit("DATABASE_URL missing — copy .env.example to .env and set it")
    conn = psycopg.connect(config.DATABASE_URL, autocommit=True)
    # Lets psycopg send/receive numpy arrays as pgvector `vector` values
    register_vector(conn)
    return conn


def reset_schema(dim: int, meta: dict) -> None:
    """Recreate the chunks table. `meta` records how this index was built (chunk size etc)."""
    conn = get_conn()
    conn.execute(f"DROP TABLE IF EXISTS {config.TABLE}")
    conn.execute(f"""
        CREATE TABLE {config.TABLE} (
            id        bigserial PRIMARY KEY,
            chunk_id  text UNIQUE NOT NULL,
            source    text NOT NULL,
            content   text NOT NULL,
            embedding vector({dim}) NOT NULL,
            -- Parent-child indexes only: the larger section sent to the LLM when this chunk matches
            parent_id      text,
            parent_content text,
            -- Postgres full-text search vector, kept in sync automatically
            tsv       tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED
        )
    """)
    conn.execute(f"CREATE INDEX ON {config.TABLE} USING gin (tsv)")
    # HNSW = approximate nearest-neighbour index; vector_cosine_ops matches the <=> operator
    conn.execute(f"CREATE INDEX ON {config.TABLE} USING hnsw (embedding vector_cosine_ops)")
    conn.execute("CREATE TABLE IF NOT EXISTS index_meta (id int PRIMARY KEY DEFAULT 1, meta jsonb NOT NULL)")
    conn.execute("""INSERT INTO index_meta (id, meta) VALUES (1, %s)
                    ON CONFLICT (id) DO UPDATE SET meta = EXCLUDED.meta""", (Jsonb(meta),))


def index_stats() -> dict:
    """What's currently indexed. Zeros if ingest hasn't run yet."""
    try:
        docs, chunks, avg_words = get_conn().execute(
            f"""SELECT count(DISTINCT source), count(*),
                       coalesce(avg(array_length(regexp_split_to_array(trim(content), '\\s+'), 1)), 0)
                FROM {config.TABLE}"""
        ).fetchone()
    except psycopg.errors.UndefinedTable:
        return {"docs": 0, "chunks": 0, "avg_words": 0, "meta": {}}
    return {"docs": docs, "chunks": chunks, "avg_words": round(float(avg_words)), "meta": index_meta()}


def index_meta() -> dict:
    """How the current index was built (chunk size, overlap, built_at...). Empty if never built."""
    try:
        row = get_conn().execute("SELECT meta FROM index_meta WHERE id = 1").fetchone()
    except psycopg.errors.UndefinedTable:
        return {}
    return row[0] if row else {}
