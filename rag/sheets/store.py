"""Write cleaned sheets into Postgres, one table per sheet in the `sheets` schema."""
import pandas as pd

from rag.logger import get_logger
from rag.sheets.etl import Sheet

log = get_logger("sheets.store")

SCHEMA = "sheets"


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
