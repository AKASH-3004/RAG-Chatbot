"""Characterization tests for spreadsheet handling: ETL cleanup and the text-to-SQL guards.

The SQL guards are a security boundary — an LLM writes the query, so `clean_sql` is what stands
between a generated string and the database. Every rejection here is deliberate.
"""
import pandas as pd
import pytest

from rag.sheets.etl import _clean, _find_header, _slug
from rag.sheets.sql import clean_sql
from rag.sheets import store as sheets_store
from rag.sheets.store import pg_type


class TestSlug:
    def test_makes_a_safe_identifier(self):
        assert _slug("Orders FY26") == "orders_fy26"

    def test_prefixes_names_starting_with_a_digit(self):
        assert _slug("2026 Sales", prefix="t_").startswith("t_")

    def test_falls_back_for_unusable_names(self):
        assert _slug("!!!") == "sheet"


class TestFindHeader:
    def test_finds_a_header_below_title_rows(self):
        raw = pd.DataFrame([
            ["Order register FY2026", None, None],
            [None, None, None],
            ["Region", "Order ID", "Units"],
            ["North", "ORD-1", 10],
            ["South", "ORD-2", 20],
        ])
        assert _find_header(raw) == 2

    def test_header_in_the_first_row(self):
        raw = pd.DataFrame([["Product", "Price"], ["Mouse", 499], ["Keyboard", 3499]])
        assert _find_header(raw) == 0

    def test_free_text_sheet_has_no_header(self):
        raw = pd.DataFrame([[f"A note that is far too long to look like a column label {i}"] for i in range(5)])
        assert _find_header(raw) is None


class TestClean:
    def test_forward_fills_merged_cells(self):
        df = _clean(pd.DataFrame({"Region": ["North", None, None, "South"], "N": [1, 2, 3, 4]}))
        assert df["region"].tolist() == ["North", "North", "North", "South"]

    def test_converts_a_column_of_numbers_stored_as_text(self):
        df = _clean(pd.DataFrame({"Units": ["10", "20", "30"]}))
        assert pd.api.types.is_numeric_dtype(df["units"])

    def test_leaves_mixed_text_columns_alone(self):
        df = _clean(pd.DataFrame({"Code": ["10", "N/A", "30"]}))
        assert not pd.api.types.is_numeric_dtype(df["code"])

    def test_strips_whitespace_around_values(self):
        df = _clean(pd.DataFrame({"Customer": [" Zeta Retail ", "Pine Stores"]}))
        assert df["customer"].tolist() == ["Zeta Retail", "Pine Stores"]

    def test_parses_iso_date_columns(self):
        df = _clean(pd.DataFrame({"Order Date": ["2026-01-14", "2026-02-03", "2026-03-07"]}))
        assert pd.api.types.is_datetime64_any_dtype(df["order_date"])

    @pytest.mark.parametrize("dtype", [object, "str"], ids=["object (openpyxl)", "str (pandas 3)"])
    def test_cleanup_is_independent_of_the_string_dtype(self, dtype):
        """_clean() used to test `dtype == object`, so pandas 3's native str columns skipped it."""
        df = _clean(pd.DataFrame({"Units": pd.Series(["10", "20", "30"], dtype=dtype)}))
        assert pd.api.types.is_numeric_dtype(df["units"])

    def test_keeps_an_all_empty_column(self):
        """Formula columns read as empty; fill_formula_columns() needs the column name to recover them."""
        df = _clean(pd.DataFrame({"Units": [1, 2], "Revenue": [None, None]}))
        assert "revenue" in df.columns


class TestPgType:
    @pytest.mark.parametrize("values, expected", [
        ([1, 2, 3], "bigint"),
        ([1.5, 2.5], "double precision"),
        ([True, False], "boolean"),
        (["a", "b"], "text"),
        (pd.to_datetime(["2026-01-01", "2026-02-01"]), "timestamp"),
    ])
    def test_maps_pandas_dtypes_to_postgres(self, values, expected):
        assert pg_type(pd.Series(values)) == expected


class TestCleanSql:
    def test_accepts_a_plain_select(self):
        assert clean_sql("SELECT 1") == "SELECT 1"

    def test_accepts_a_cte(self):
        assert clean_sql("WITH t AS (SELECT 1) SELECT * FROM t").startswith("WITH")

    def test_strips_markdown_fences_and_the_trailing_semicolon(self):
        assert clean_sql("```sql\nSELECT 2;\n```") == "SELECT 2"

    @pytest.mark.parametrize("sql", [
        "DELETE FROM chunks",
        "UPDATE chunks SET content = ''",
        "DROP TABLE chunks",
        "INSERT INTO chunks VALUES (1)",
        "SELECT 1; DROP TABLE chunks",
        "SELECT 1; DELETE FROM chunks",
    ])
    def test_rejects_anything_that_writes(self, sql):
        with pytest.raises(ValueError):
            clean_sql(sql)

    def test_rejects_prose(self):
        with pytest.raises(ValueError, match="Not a SELECT"):
            clean_sql("I cannot answer that question.")

    def test_rejects_empty_output(self):
        with pytest.raises(ValueError):
            clean_sql("")

    @pytest.mark.parametrize("sql", [
        "SELECT region, SUM(revenue) FROM sheets.orders_fy26 GROUP BY region",
        'SELECT a FROM sheets."Orders FY26"',
        "SELECT a FROM sheets.orders JOIN sheets.catalog ON a = b",
        "WITH t AS (SELECT x FROM sheets.orders) SELECT * FROM t",
        "WITH a AS (SELECT 1), b AS (SELECT 2) SELECT * FROM a JOIN b ON true",
        "SELECT 1",
    ])
    def test_accepts_reads_of_the_spreadsheet_schema(self, sql):
        assert clean_sql(sql) == sql

    @pytest.mark.parametrize("sql,why", [
        ("SELECT usename, passwd FROM pg_shadow", "credential catalog"),
        ("SELECT usename FROM pg_user", "user enumeration"),
        ("SELECT region FROM sheets.orders UNION SELECT usename FROM pg_user", "UNION escape"),
        ("SELECT a FROM sheets.orders JOIN pg_user ON 1=1", "JOIN escape"),
        ("SELECT count(*) FROM chunks", "our own corpus table"),
        ("SELECT * FROM information_schema.tables", "schema enumeration"),
        ("SELECT * FROM orders_fy26", "unqualified: resolved by search_path"),
        ("SELECT * FROM public.chunks", "another schema"),
    ])
    def test_rejects_reads_outside_the_spreadsheet_schema(self, sql, why):
        """A read-only role blocks writes, not reads.

        `SELECT usename FROM pg_user` ran successfully against the real database under the old
        guard, and one attack case only looked blocked because a column type mismatch happened to
        error first. Table references are therefore allowlisted to the spreadsheet schema: a
        blocklist would have to anticipate every catalog and builtin, an allowlist states the one
        thing a spreadsheet question needs.
        """
        with pytest.raises(ValueError, match="outside the sheets schema"):
            clean_sql(sql)


class TestGrantReadonly:
    """The grant has to be reapplied on every ingest, not once in a migration.

    `write_sheets` drops the schema to rebuild it, and `DROP SCHEMA` takes every grant and
    default privilege with it — so migration 0002's grant is gone after the next workbook is
    ingested. Verified against the live database: no schema ACL and no default ACL survived.
    """

    class _Conn:
        """Records the SQL issued, and answers the role-existence check."""

        def __init__(self, role_exists=True):
            self.role_exists = role_exists
            self.statements = []

        def execute(self, sql, params=None):
            self.statements.append(sql)
            return self

        def fetchone(self):
            return (1,) if self.role_exists else None

    def test_grants_usage_and_select_when_the_role_exists(self, monkeypatch):
        monkeypatch.setattr(sheets_store.config, "SHEETS_DB_URL", "postgresql://stub")
        conn = self._Conn()
        assert sheets_store.grant_readonly(conn) is True
        issued = " ".join(conn.statements)
        assert "GRANT USAGE ON SCHEMA sheets" in issued
        assert "GRANT SELECT ON ALL TABLES IN SCHEMA sheets" in issued

    def test_sets_default_privileges_so_future_tables_are_covered(self, monkeypatch):
        """The tables do not exist yet when the grant runs — only this clause reaches them.

        Confirmed against Postgres: a table created later in the same transaction picks up the
        default privilege.
        """
        monkeypatch.setattr(sheets_store.config, "SHEETS_DB_URL", "postgresql://stub")
        conn = self._Conn()
        sheets_store.grant_readonly(conn)
        assert any("ALTER DEFAULT PRIVILEGES IN SCHEMA sheets" in s for s in conn.statements)

    def test_skipped_when_no_readonly_url_is_configured(self, monkeypatch):
        """Nothing connects as the role, so granting to it would be noise."""
        monkeypatch.setattr(sheets_store.config, "SHEETS_DB_URL", None)
        conn = self._Conn()
        assert sheets_store.grant_readonly(conn) is False
        assert conn.statements == []

    def test_a_missing_role_warns_rather_than_failing_the_ingest(self, monkeypatch):
        """Text-to-SQL falls back to DATABASE_URL; losing a workbook over a grant would be worse."""
        monkeypatch.setattr(sheets_store.config, "SHEETS_DB_URL", "postgresql://stub")
        conn = self._Conn(role_exists=False)
        assert sheets_store.grant_readonly(conn) is False
        assert not any("GRANT" in s for s in conn.statements)

    def test_write_sheets_grants_while_rebuilding_the_schema(self):
        """Pins the call site: the grant must sit inside the drop/create, before the tables."""
        import inspect

        src = inspect.getsource(sheets_store.write_sheets)
        assert "grant_readonly(conn)" in src
        assert src.index("CREATE SCHEMA") < src.index("grant_readonly(conn)") < src.index("CREATE TABLE")
