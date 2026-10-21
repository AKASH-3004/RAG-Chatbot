"""Spreadsheets: pandas ETL → Postgres tables, plus read-only text-to-SQL over them.

Why not plain RAG for spreadsheets: retrieval can answer *lookups* ("what is SKU-MN-34?") because
the answer sits in one row, but not *aggregations* ("total revenue by region") — the answer is
computed from every row, and no top-k selection of chunks contains it. So each sheet goes to two
places:
  1. a real Postgres table (`sheets` schema) → aggregations answered by SQL;
  2. a "sheet card" in the vector index (columns, types, row count, sample rows) → so retrieval can
     tell *which* sheet is relevant, and so lookup questions still work through the normal pipeline.

Safety: the LLM only ever writes a single SELECT. It runs as a read-only Postgres user (see
SHEETS_DB_URL), inside a read-only transaction with a statement timeout and a LIMIT.
"""
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from rag import config, llm
from rag.logger import get_logger

log = get_logger("tabular")

SCHEMA = "sheets"
MAX_SAMPLE_ROWS = 3


@dataclass
class Sheet:
    source: str          # file name, e.g. acmecart_sales_fy26.xlsx
    name: str            # sheet name as written in Excel
    table: str           # Postgres table name in the `sheets` schema
    df: pd.DataFrame
    notes: list[str]     # free-text lines found above/outside the table (titles, footnotes)


# ---------------- ETL ----------------

def _slug(text: str, prefix: str = "t_") -> str:
    """Postgres identifier: lowercase, underscores, never starts with a digit."""
    s = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "sheet"
    return (prefix + s if s[0].isdigit() else s)[:60]


def _texts(frame: pd.DataFrame) -> list[str]:
    """Non-empty text cells of a frame, in reading order (titles, notes, free-text sheets)."""
    return [t for v in frame.to_numpy().ravel() if (t := str(v).strip()) and not pd.isna(v)]


def _find_header(raw: pd.DataFrame) -> int | None:
    """Index of the header row: the first row where most cells are short, non-numeric labels and
    the row below it is at least as full. Spreadsheets often put a title and a blank row on top."""
    for i in range(min(len(raw), 10)):
        row = raw.iloc[i]
        filled = row.notna().sum()
        if filled < 2 or filled < raw.notna().sum(axis=1).max() * 0.6:
            continue
        labels = [v for v in row.dropna() if isinstance(v, str) and 0 < len(v) < 40]
        if len(labels) >= filled * 0.8:
            return i
    return None


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    # Only drop empty *rows* here: an all-empty column may be an uncached formula column,
    # which fill_formula_columns() can still recover (it needs the column name).
    df = df.dropna(axis=0, how="all")
    df.columns = [_slug(str(c), prefix="col_") for c in df.columns]
    # Merged cells arrive as a value followed by NaNs — carry the value down its group
    for col in df.columns:
        if df[col].notna().sum() and df[col].isna().mean() > 0.3:
            df[col] = df[col].ffill()  # merged cells: value then NaNs — carry it down the group
    for col in df.columns:
        s = df[col]
        if s.notna().any() and s.dtype == object:
            s = s.map(lambda v: v.strip() if isinstance(v, str) else v)
            # Numbers exported as text ("120"): convert only if the whole column converts
            num = pd.to_numeric(s, errors="coerce")
            if num.notna().sum() == s.notna().sum() and s.notna().sum():
                s = num
            elif s.notna().sum() and s.astype(str).str.match(r"\d{4}-\d{2}-\d{2}").mean() > 0.5:
                s = pd.to_datetime(s, errors="coerce", format="mixed")
        df[col] = s
    return df.reset_index(drop=True)


def read_workbook(path: Path) -> list[Sheet]:
    """Every sheet of a workbook, cleaned. Sheets with no detectable table become notes only."""
    sheets = []
    for name, raw in pd.read_excel(path, sheet_name=None, header=None).items():
        raw = raw.dropna(axis=0, how="all").dropna(axis=1, how="all")
        if raw.empty:
            continue
        header_at = _find_header(raw)
        if header_at is None:  # free-text sheet (e.g. "Notes"): no table, keep the text
            sheets.append(Sheet(path.name, name, _slug(f"{path.stem}_{name}"), pd.DataFrame(), _texts(raw)))
            continue
        notes = _texts(raw.iloc[:header_at])  # titles/footnotes above the table
        df = raw.iloc[header_at + 1:].copy()
        df.columns = [str(c) for c in raw.iloc[header_at]]
        sheets.append(Sheet(path.name, name, _slug(f"{path.stem}_{name}"), _clean(df), notes))
    return sheets


def fill_formula_columns(sheet: Sheet) -> None:
    """Formula columns read as empty unless a spreadsheet app cached their values. Recompute the
    common 'a * b' case so the data is usable; anything else is dropped with a warning."""
    for col in list(sheet.df.columns):
        if sheet.df[col].notna().any():
            continue
        numeric = [c for c in sheet.df.columns if pd.api.types.is_numeric_dtype(sheet.df[c]) and
                   sheet.df[c].notna().any()]
        if col == "revenue" and {"units", "unit_price"} <= set(numeric):
            sheet.df[col] = sheet.df["units"] * sheet.df["unit_price"]
            log.info("recomputed empty formula column %r in %s", col, sheet.name)
        else:
            log.warning("dropping empty column %r in %s (uncached formula?)", col, sheet.name)
            sheet.df = sheet.df.drop(columns=[col])


# ---------------- Postgres ----------------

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


def schema_card(sheet: Sheet) -> str:
    """Markdown description of one sheet: what the text index stores and what text-to-SQL reads."""
    lines = [f"## Spreadsheet: {sheet.source} — sheet \"{sheet.name}\""]
    if sheet.notes:
        lines.append("Notes: " + " ".join(sheet.notes))
    if sheet.df.empty:
        return "\n\n".join(lines)
    lines.append(f"SQL table: `{SCHEMA}.{sheet.table}` ({len(sheet.df)} rows). Columns:")
    for c in sheet.df.columns:
        s = sheet.df[c]
        if pd.api.types.is_numeric_dtype(s) and s.notna().any():
            detail = f"min {s.min():g}, max {s.max():g}"
        elif s.nunique() <= 8 and s.notna().any():
            detail = "values: " + ", ".join(str(v) for v in sorted(map(str, s.dropna().unique())))
        else:
            detail = f"{s.nunique()} distinct values"
        lines.append(f"- `{c}` ({pg_type(s)}) — {detail}")
    sample = sheet.df.head(MAX_SAMPLE_ROWS).to_markdown(index=False)
    lines.append(f"Sample rows:\n\n{sample}")
    return "\n\n".join(lines)


def row_text(sheet: Sheet, row: pd.Series) -> str:
    """One row as a sentence, so lookup questions can be answered by normal retrieval."""
    pairs = "; ".join(f"{c.replace('_', ' ')}: {row[c]}" for c in sheet.df.columns if pd.notna(row[c]))
    return f"{sheet.source} — {sheet.name}: {pairs}"


def to_markdown(path: Path, max_row_chunks: int = config.SHEET_ROW_CHUNKS) -> str:
    """Workbook → Markdown for the normal chunking pipeline, and the SQL tables as a side effect."""
    sheets = read_workbook(path)
    for sheet in sheets:
        fill_formula_columns(sheet)
    write_sheets(sheets)
    parts = []
    for sheet in sheets:
        parts.append(schema_card(sheet))
        # Small sheets also go in row by row (lookups); large ones rely on the card + SQL
        if 0 < len(sheet.df) <= max_row_chunks:
            parts.append("\n\n".join(f"### Row {i + 1}\n{row_text(sheet, r)}"
                                     for i, (_, r) in enumerate(sheet.df.iterrows())))
    return "\n\n".join(parts)


# ---------------- Text-to-SQL ----------------

SQL_PROMPT = """You write one read-only PostgreSQL query. Schema:

{schema}

Question: {question}

Rules:
- A single SELECT statement. No INSERT/UPDATE/DELETE/DDL, no semicolons beyond the final one.
- Use the exact schema-qualified table names shown above.
- Apply only the filters the question actually states or clearly implies. Do NOT invent filters:
  "how many units of X were sold" means all rows for X, not only the delivered ones. Exclude
  returned/cancelled rows only when the question asks for realised/net revenue or says to exclude them.
- For "which X has the most/least Y" questions, select the value alongside the label
  (e.g. `SELECT region, SUM(revenue) ...`), so the answer can quote the supporting number.
- Return only the SQL, no explanation, no markdown fences."""

_WRITE = re.compile(r"\b(insert|update|delete|drop|alter|create|truncate|grant|revoke|copy|call|do)\b", re.I)


def tables_schema() -> str:
    """The schema text shown to the LLM: every sheet card currently in the database."""
    from rag.store import get_store

    rows = get_store().conn.execute(
        "SELECT content FROM chunks WHERE content LIKE %s ORDER BY chunk_id", (f"%SQL table: `{SCHEMA}.%",)
    ).fetchall()
    return "\n\n".join(r[0] for r in rows)


def clean_sql(text: str) -> str:
    sql = re.sub(r"^```[a-z]*|```$", "", (text or "").strip(), flags=re.M).strip().rstrip(";").strip()
    if not sql.lower().startswith(("select", "with")):
        raise ValueError(f"Not a SELECT query: {sql[:120]!r}")
    if _WRITE.search(sql):
        raise ValueError(f"Query contains a write statement: {sql[:120]!r}")
    return sql


def run_sql(sql: str, limit: int = config.SQL_ROW_LIMIT) -> list[dict]:
    """Run a validated SELECT as the read-only user, in a read-only transaction with a timeout."""
    import psycopg

    url = config.SHEETS_DB_URL or config.DATABASE_URL
    with psycopg.connect(url) as conn:  # own connection: read-only, never the pipeline's
        conn.read_only = True
        with conn.cursor() as cur:
            cur.execute(f"SET LOCAL statement_timeout = {config.SQL_TIMEOUT_MS}")
            cur.execute(f"SELECT * FROM ({sql}) AS q LIMIT {limit}")
            cols = [d.name for d in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]


def answer_with_sql(question: str, model: str) -> dict:
    """question → SQL → rows. Raises ValueError if the model doesn't produce a safe SELECT."""
    schema = tables_schema()
    if not schema:
        raise ValueError("No spreadsheet tables indexed — ingest a .xlsx file first")
    text, usage = llm.chat([{"role": "user", "content": SQL_PROMPT.format(schema=schema, question=question)}],
                           model, max_tokens=400)
    sql = clean_sql(text)
    rows = run_sql(sql)
    log.info("sql | %s | %d rows | %s", sql.replace("\n", " ")[:160], len(rows), usage)
    return {"sql": sql, "rows": rows, "usage": usage}


# ---------------- Routing ----------------

ROUTER_PROMPT = """Decide how to answer a question about these documents.

Spreadsheet tables available:
{schema}

Question: {question}

Answer "sql" if answering needs scanning or computing over the spreadsheet rows: totals, averages,
counts, ranking, grouping, "per region/month", "how many", "top N", comparisons across rows, or
listing/filtering rows that match a condition ("which orders are pending", "orders after March").
Answer "retrieval" for everything else: prose documents, single-row lookups, definitions, policies.
If no spreadsheet table is relevant, answer "retrieval".

Reply with exactly one word: sql or retrieval."""

# Cheap pre-filter: skip the router LLM call unless the question looks like an aggregation
AGGREGATION_HINT = re.compile(
    r"\b(total|sum|average|avg|mean|median|count|how many|how much|most|least|highest|lowest|top|bottom|"
    r"rank|per (region|month|product|category|customer)|by (region|month|product|category|customer)|"
    r"revenue|margin|stock|compare|trend|breakdown|which (orders|rows|customers|products)|list all)\b", re.I)


def should_use_sql(question: str, model: str) -> bool:
    """True if the question is an aggregation over spreadsheet rows."""
    if not AGGREGATION_HINT.search(question):
        return False
    schema = tables_schema()
    if not schema:
        return False
    text, _ = llm.chat([{"role": "user", "content": ROUTER_PROMPT.format(schema=schema, question=question)}],
                       model, max_tokens=5)
    return "sql" in (text or "").strip().lower()


SQL_ANSWER_PROMPT = """Answer the question from this SQL result. Be concise and quote the numbers exactly.
If the result is empty, say the data does not contain an answer.

Question: {question}
SQL: {sql}
Result rows (JSON): {rows}"""
