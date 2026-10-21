"""Text-to-SQL over the spreadsheet tables, and the router that decides when to use it.

Safety boundary: an LLM writes the query, so `clean_sql` rejects anything that is not a single
SELECT, and `run_sql` executes it as a read-only role in a read-only transaction with a timeout
and a LIMIT. Generated *pandas* would be arbitrary code execution; SQL can be locked down by the
database itself.
"""
import re

from rag import config, llm
from rag.logger import get_logger
from rag.sheets.store import SCHEMA

log = get_logger("sheets.sql")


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
            return [dict(zip(cols, row, strict=True)) for row in cur.fetchall()]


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
