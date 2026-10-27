"""Write cleaned sheets into Postgres, one table per sheet in the `sheets` schema."""
import pandas as pd

from rag import config
from rag.logger import get_logger
from rag.sheets.etl import Sheet

log = get_logger("sheets.store")

SCHEMA = "sheets"
# The role text-to-SQL connects as. Kept here because this module owns the schema's lifecycle:
# every ingest drops and recreates it, which also drops every grant on it.
READONLY_ROLE = "rag_readonly"


_PG_TYPES = {"i": "bigint", "u": "bigint", "f": "double precision", "b": "boolean", "M": "timestamp"}


def pg_type(series: pd.Series) -> str:
    return _PG_TYPES.get(series.dtype.kind, "text")


def write_sheets(sheets: list[Sheet]) -> dict:
    """Replace the `sheets` schema with one table per sheet. Returns {table: rows}."""
    from rag.store import PgVectorStore, get_store

    store = get_store()
    if not isinstance(store, PgVectorStore):
        raise SystemExit("Spreadsheet tables need VECTOR_STORE=pgvector (Pinecone has no SQL engine)")
    conn = store.conn
    written = {}
    with conn.transaction():
        conn.execute(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE")
        conn.execute(f"CREATE SCHEMA {SCHEMA}")
        grant_readonly(conn)
        for sheet in sheets:
            if sheet.df.empty:
                continue
            cols = ", ".join(f'"{c}" {pg_type(sheet.df[c])}' for c in sheet.df.columns)
            conn.execute(f'CREATE TABLE {SCHEMA}."{sheet.table}" ({cols})')
            placeholders = ", ".join(["%s"] * len(sheet.df.columns))
            quoted = ", ".join(f'"{c}"' for c in sheet.df.columns)
            rows = [tuple(None if pd.isna(v) else v for v in row)
                    for row in sheet.df.itertuples(index=False, name=None)]
            with conn.cursor() as cur:
                cur.executemany(f'INSERT INTO {SCHEMA}."{sheet.table}" ({quoted}) VALUES ({placeholders})', rows)
            written[sheet.table] = len(rows)
            log.info("sheet | %s.%s | %d rows | %d cols", sheet.source, sheet.name, len(rows), len(sheet.df.columns))
    return written


def grant_readonly(conn) -> bool:
    """Let the read-only role read this schema, and nothing else. Returns whether it was granted.

    This has to run on every ingest, not once in a migration. `write_sheets` drops the schema to
    rebuild it, and `DROP SCHEMA` takes every grant and default privilege with it — so a grant
    made by migration `0002` is gone the next time a workbook is ingested. (That migration also
    only ever runs once, so the documented "create the role, then upgrade" path silently does
    nothing for anyone already at head.) A state check in the code that owns the schema is the
    same pattern `PgVectorStore.resize` uses, and for the same reason.

    A missing role is not an error: text-to-SQL falls back to `DATABASE_URL`, which `run_sql`
    warns about. Granting is pointless when that fallback is in use, so it is skipped.
    """
    if not config.SHEETS_DB_URL:
        return False
    if not conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (READONLY_ROLE,)).fetchone():
        log.warning("SHEETS_DB_URL is set but role %r does not exist — see COMMANDS.md", READONLY_ROLE)
        return False
    # Identifiers cannot be parameterised, so the role name is a module constant, never input
    conn.execute(f"GRANT USAGE ON SCHEMA {SCHEMA} TO {READONLY_ROLE}")
    conn.execute(f"GRANT SELECT ON ALL TABLES IN SCHEMA {SCHEMA} TO {READONLY_ROLE}")
    conn.execute(f"ALTER DEFAULT PRIVILEGES IN SCHEMA {SCHEMA} GRANT SELECT ON TABLES TO {READONLY_ROLE}")
    log.info("granted SELECT on %s to %s", SCHEMA, READONLY_ROLE)
    return True
