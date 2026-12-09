"""Text-to-SQL over the spreadsheet tables, and the router that decides when to use it.

Safety boundary: an LLM writes the query, so `clean_sql` rejects anything that is not a single
SELECT, and `run_sql` executes it as a read-only role in a read-only transaction with a timeout
and a LIMIT. Generated *pandas* would be arbitrary code execution; SQL can be locked down by the
database itself.
"""
import re
from functools import lru_cache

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
# Every table a query reads. FROM/JOIN is where a table name can appear in a SELECT; the name may
# be schema-qualified and either part may be double-quoted.
_TABLE_REF = re.compile(r'\b(?:from|join)\s+("?[\w$]+"?(?:\s*\.\s*"?[\w$]+"?)?)', re.I)
# A bare SELECT needs no table ("SELECT 1"), so an empty reference list is fine.
_ALLOWED_SCHEMA = SCHEMA


def tables_schema() -> str:
    """The schema text shown to the LLM: every sheet card currently in the database."""
    from rag.store import get_store

    rows = get_store().conn.execute(
        "SELECT content FROM chunks WHERE content LIKE %s ORDER BY chunk_id", (f"%SQL table: `{SCHEMA}.%",)
    ).fetchall()
    return "\n\n".join(r[0] for r in rows)


def clean_sql(text: str) -> str:
    """Validate LLM-written SQL, or raise. Three checks, each covering a different failure.

    Rejecting writes is not enough on its own: a read-only role still permits *reads*, so a
    `SELECT usename FROM pg_user` or `SELECT count(*) FROM chunks` passed the earlier guard and
    ran. One attack case appeared to be blocked but was only saved by a column type mismatch.

    So table references are allowlisted to the spreadsheet schema rather than blocklisted by
    name — a blocklist has to anticipate `pg_user`, `pg_shadow`, `information_schema`,
    `pg_read_file` and whatever is added in the next Postgres release, while an allowlist states
    the only thing a spreadsheet question legitimately needs.
    """
    sql = re.sub(r"^```[a-z]*|```$", "", (text or "").strip(), flags=re.M).strip().rstrip(";").strip()
    if not sql.lower().startswith(("select", "with")):
        raise ValueError(f"Not a SELECT query: {sql[:120]!r}")
    if _WRITE.search(sql):
        raise ValueError(f"Query contains a write statement: {sql[:120]!r}")
    if foreign := _foreign_tables(sql):
        raise ValueError(f"Query reads outside the {_ALLOWED_SCHEMA} schema: {', '.join(foreign)}")
    if reaching := _system_functions(sql):
        raise ValueError(f"Query calls a system function: {', '.join(reaching)}")
    return sql


# Functions that read outside the database: the file system, the server's settings, the network.
# `_foreign_tables` cannot see these — `SELECT pg_read_file('/etc/passwd')` has no FROM clause, so
# the table allowlist is never consulted and the query passed every other check. Postgres also
# refuses them for `rag_readonly`, so this is the second of two locks; it is here because the
# guard's stated job is to validate before interpolating, not to rely on a grant it does not own.
#
# A prefix match on the families rather than a list of names: `pg_read_file`, `pg_read_binary_file`
# and `pg_stat_file` are one idea, and a blocklist of exact names would need updating with every
# Postgres release. A spreadsheet question needs none of them.
_SYSTEM_FUNCTION = re.compile(
    r"\b(pg_read\w*|pg_ls\w*|pg_stat_file|pg_sleep\w*|lo_\w+|dblink\w*|"
    r"pg_logical\w*|pg_file\w*|current_setting|set_config|pg_reload_conf|"
    r"pg_terminate_backend|pg_cancel_backend|query_to_xml)\s*\(", re.I)


def _system_functions(sql: str) -> list[str]:
    """System-function calls in the query, which a spreadsheet aggregation never needs."""
    return sorted({m.group(1).lower() for m in _SYSTEM_FUNCTION.finditer(sql)})


def _foreign_tables(sql: str) -> list[str]:
    """Table references that are not in the spreadsheet schema.

    A CTE name is a reference to the query's own result, not a table, so names defined by
    `WITH x AS (...)` are allowed — otherwise every CTE query would be rejected.
    """
    cte_names = {m.group(1).strip('"').lower()
                 for m in re.finditer(r'(?:with|,)\s+("?[\w$]+"?)\s+as\s*\(', sql, re.I)}
    foreign = []
    for raw in _TABLE_REF.findall(sql):
        ref = re.sub(r"\s+", "", raw)
        parts = [part.strip('"').lower() for part in ref.split(".")]
        if len(parts) == 2:
            if parts[0] != _ALLOWED_SCHEMA:
                foreign.append(raw)
        elif parts[0] not in cte_names:
            # Unqualified: resolved by search_path, so it is not provably a spreadsheet table
            foreign.append(raw)
    return foreign


def run_sql(sql: str, limit: int = config.SQL_ROW_LIMIT) -> list[dict]:
    """Run a validated SELECT as the read-only user, in a read-only transaction with a timeout."""
    import psycopg

    url = config.SHEETS_DB_URL or config.DATABASE_URL
    if not config.SHEETS_DB_URL:
        # Warn once per process: without a dedicated role, LLM-written SQL runs with the
        # pipeline's own privileges. `clean_sql` is then the only thing standing in front of it,
        # and defence in depth means not relying on a single check.
        _warn_missing_readonly_role()
    with psycopg.connect(url) as conn:  # own connection: read-only, never the pipeline's
        conn.read_only = True
        with conn.cursor() as cur:
            cur.execute(f"SET LOCAL statement_timeout = {config.SQL_TIMEOUT_MS}")
            cur.execute(f"SELECT * FROM ({sql}) AS q LIMIT {limit}")
            cols = [d.name for d in cur.description]
            return [dict(zip(cols, row, strict=True)) for row in cur.fetchall()]


@lru_cache(maxsize=1)
def _warn_missing_readonly_role() -> None:
    log.warning("SHEETS_DB_URL is not set — generated SQL runs as the main database role. "
                "Set a read-only role (see COMMANDS.md) so clean_sql is not the only safeguard.")


def answer_with_sql(question: str, model: str) -> dict:
    """question → SQL → rows. Raises ValueError if the model doesn't produce a safe SELECT."""
    schema = tables_schema()
    if not schema:
        raise ValueError("No spreadsheet has been uploaded yet, so there are no figures to "
                         "calculate from. Upload an .xlsx file and try again.")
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
