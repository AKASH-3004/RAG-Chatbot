-- Runs once, on an empty data directory, as the Postgres superuser.
--
-- Two things that need superuser and therefore cannot be Alembic migrations. CLAUDE.md's rule is
-- that *code* never issues DDL; this is the database being provisioned before any code runs.

-- pgvector. The image ships the extension compiled in, but an extension still has to be enabled
-- per database, and only a superuser may do it.
CREATE EXTENSION IF NOT EXISTS vector;

-- The role that generated SQL connects as (rag/sheets/sql.py). Without it, LLM-written SQL runs
-- with the pipeline's own privileges and `clean_sql` becomes the only thing in front of it —
-- which is why the code logs a warning when it is missing.
--
-- It owns nothing and is granted nothing here: rag/sheets/store.py re-grants SELECT on the
-- `sheets` schema after every ingest, because each ingest drops the schema and every grant with
-- it. All this has to do is exist.
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'rag_readonly') THEN
        CREATE ROLE rag_readonly LOGIN PASSWORD 'rag_readonly';
    END IF;
END
$$;

-- Explicitly denied the one privilege every role gets by default: without this, rag_readonly can
-- CREATE objects in `public`, which is not what "read-only" promises.
--
-- Nothing else is granted here. Migration 0002 already owns every grant this role needs (CONNECT,
-- USAGE and SELECT on `sheets`, plus default privileges for the tables each ingest recreates) and
-- skips itself with a message when the role is absent — which is what happens on a host without
-- the sudo step. Creating the role here is precisely what lets that migration take its real path.
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
