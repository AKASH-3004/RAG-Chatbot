"""Read a workbook into clean DataFrames.

Real exports are messy in predictable ways: a title row above the header, merged cells written once
and then blank, numbers stored as text, mixed date formats, and formula columns whose values were
never cached. Each of those is handled here so the rest of the pipeline sees ordinary tables.
"""
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from rag.logger import get_logger

log = get_logger("sheets.etl")

MAX_SAMPLE_ROWS = 3


@dataclass
class Sheet:
    source: str          # file name, e.g. acmecart_sales_fy26.xlsx
    name: str            # sheet name as written in Excel
    table: str           # Postgres table name in the `sheets` schema
    df: pd.DataFrame
    notes: list[str]     # free-text lines found above/outside the table (titles, footnotes)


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
        # Anything not already numeric/boolean/datetime holds text that may need converting.
        # Testing `dtype == object` instead missed pandas 3's native "str" columns: it worked only
        # because openpyxl happens to return object columns.
        is_text = not (pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s)
                       or pd.api.types.is_datetime64_any_dtype(s))
        if s.notna().any() and is_text:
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
