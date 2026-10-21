"""Spreadsheets: pandas ETL into Postgres, plus read-only text-to-SQL over the result.

Why spreadsheets are not plain RAG: retrieval answers *lookups* ("price of SKU-MN-34") because the
answer sits in one row, but not *aggregations* ("total revenue by region") — those are computed from
every row, and no top-k selection of chunks contains the answer. So each sheet goes to two places:
a real Postgres table (`etl` + `store`) for SQL, and a "sheet card" in the vector index so retrieval
knows which sheet is relevant.

The public surface is re-exported here, so callers import `rag.sheets`, not its internals.
"""
from rag.sheets.etl import Sheet, fill_formula_columns, read_workbook
from rag.sheets.markdown import to_markdown
from rag.sheets.sql import (
    SQL_ANSWER_PROMPT,
    answer_with_sql,
    clean_sql,
    run_sql,
    should_use_sql,
    tables_schema,
)
from rag.sheets.store import SCHEMA, pg_type, write_sheets

__all__ = [
    "SCHEMA", "SQL_ANSWER_PROMPT", "Sheet", "answer_with_sql", "clean_sql", "fill_formula_columns",
    "pg_type", "read_workbook", "run_sql", "should_use_sql", "tables_schema", "to_markdown", "write_sheets",
]
