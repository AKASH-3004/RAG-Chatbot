"""Render sheets as Markdown for the normal chunking pipeline.

Each sheet contributes a "card" (columns, types, ranges, sample rows) so retrieval can tell which
sheet a question is about; small sheets also contribute one chunk per row, so lookups work without
going through SQL at all.
"""
from pathlib import Path

import pandas as pd

from rag import config
from rag.sheets.etl import MAX_SAMPLE_ROWS, Sheet, fill_formula_columns, read_workbook
from rag.sheets.store import SCHEMA, pg_type, write_sheets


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
