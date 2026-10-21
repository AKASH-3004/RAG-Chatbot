"""Read-only role for generated SQL over spreadsheet tables.

Revision ID: 0002
Revises: 0001
Create Date: 2026-10-21

The `sheets` schema itself is created and replaced by ingest (one table per sheet, shape unknown
until a workbook is read). This migration only sets up the role that text-to-SQL connects as, so
a generated query cannot write, and cannot read the rest of the database.
"""
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None

ROLE = "rag_readonly"
PASSWORD = "rag_readonly"  # local dev only; in production create the role out of band


def upgrade() -> None:
    bind = op.get_bind()
    op.execute("CREATE SCHEMA IF NOT EXISTS sheets")
    exists = bind.exec_driver_sql(f"SELECT 1 FROM pg_roles WHERE rolname = '{ROLE}'").first()
    if not exists:
        # Creating a role needs superuser; the migration runs as the app user. Skip with a clear
        # message instead of failing — text-to-SQL then falls back to DATABASE_URL (see config).
        print(f"\n  NOTE: role '{ROLE}' does not exist and this user cannot create it.\n"
              f"  Run once as a superuser, then re-run this migration:\n"
              f"    sudo -u postgres psql -c \"CREATE ROLE {ROLE} LOGIN PASSWORD '{PASSWORD}';\"\n")
        return
    op.execute(f"GRANT CONNECT ON DATABASE {bind.engine.url.database} TO {ROLE}")
    op.execute(f"GRANT USAGE ON SCHEMA sheets TO {ROLE}")
    # Ingest drops and recreates the schema, so the grant must apply to future tables too
    op.execute(f"GRANT SELECT ON ALL TABLES IN SCHEMA sheets TO {ROLE}")
    op.execute(f"ALTER DEFAULT PRIVILEGES IN SCHEMA sheets GRANT SELECT ON TABLES TO {ROLE}")
    # Deliberately NOT granted: the public schema (chunks, index_meta) stays invisible to this role


def downgrade() -> None:
    bind = op.get_bind()
    if not bind.exec_driver_sql(f"SELECT 1 FROM pg_roles WHERE rolname = '{ROLE}'").first():
        return
    op.execute(f"ALTER DEFAULT PRIVILEGES IN SCHEMA sheets REVOKE SELECT ON TABLES FROM {ROLE}")
    op.execute(f"REVOKE ALL ON SCHEMA sheets FROM {ROLE}")
    op.execute(f"REVOKE CONNECT ON DATABASE {bind.engine.url.database} FROM {ROLE}")
