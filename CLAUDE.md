# CLAUDE.md

Hands-on project for learning production RAG. Every change is measured with the eval harness.

## Before writing any new functionality
Do this first, every time — it is not optional:
1. **Read the existing code** for anything related. Grep for the concept, not just the name.
2. **Prefer extending what exists.** In order of preference: add a parameter or a branch to an
   existing function → add a function to the module that already owns the concern → only then
   create a new module, and only for a genuinely new responsibility.
3. **Say which existing code you looked at** and why it could or could not take the change.
4. **Check for a near-duplicate** before adding anything: if two places would do almost the same
   thing, factor out the shared part instead of copying it.

## Code rules
- **Reuse before you create.** One implementation per concern — one LLM client (`rag/llm.py`), one
  storage layer (`rag/store.py`), one warm-up (`rag/pipeline.py`); callers share it.
- **Keep it small and readable.** Short functions that do one thing; early returns over nesting;
  no dead code, no commented-out code, no speculative abstraction for a case that doesn't exist.
- **Names carry meaning.** Modules and functions are named for the concern they own
  (`chunking.chunk_structure`, `context.merge_adjacent`), not for how they are implemented.
  Private helpers start with `_`. No abbreviations that aren't already in the domain.
- **Structure follows responsibility.** Each module owns one stage of the pipeline; a file that
  needs "and" to describe it is two files. Public API at the top, helpers below it.
- **Comments explain *why*,** never what the line already says. Document trade-offs and the
  non-obvious (why a regex, why a fallback, why a magic number was chosen).
- Settings live in `rag/config.py`; secrets and provider choices in `.env`.
- Runtime knobs go through `RagSettings` so the UI, the API and the evals override the same thing.

## Workflow rules
- Measure every pipeline change: `--retrieval-only` evals for quick checks, full eval (with
  `--judge-model`) before changing a default. Read the failures, not just the averages.
- Schema changes go through **Alembic migrations** (`migrations/versions/`), never ad-hoc
  `CREATE TABLE` in code. Two deliberate exceptions, both documented where they happen:
  `rag/sheets/store.py` (spreadsheet tables — shape unknown until a workbook is read) and
  `PgVectorStore.resize` (vector column size — a state check against the current model, and a
  migration only ever runs once).
- The vector column's dimension is derived from `EMBED_MODEL` automatically; changing the model
  needs a re-ingest (`rag/ingest.py` resizes the store), never a hand-written dimension.
- Keep docs in sync with code:
  - `COMMANDS.md` — every command and flag.
  - `LEARNINGS.md` — results and findings (English).
  - API: endpoint/model descriptions in `api.py` are the Swagger docs; update them with every API
    change and re-export `docs/openapi.json`.

## Layout
- `rag/` — pipeline: `config`, `settings` (RagSettings: one declaration the API, CLI and UI
  generate themselves from), `llm` (provider-agnostic chat), `store` (vector-store backends),
  `cache` (shared Redis query cache), `loaders` (any format → Markdown), `chunking`, `embedder`,
  `retrieval`, `reranker`, `context`, `prompts`, `ingest`, `pipeline`, `logger`.
- `rag/sheets/` — spreadsheets: `etl` (workbook → clean DataFrames), `store` (→ Postgres),
  `markdown` (→ sheet cards for the index), `sql` (text-to-SQL + routing).
- `app.py` — Streamlit testing UI · `api.py` — FastAPI (Swagger at `/docs`) · `ask.py` — CLI.
- `evals/` — `run` (the loop), `scoring` (metrics), `report` (terminal output), `storage`
  (JSON + history.csv), `judge`, `metrics`, golden sets · `migrations/` — Alembic.
- `tests/` — characterization tests + `baselines/` to diff evals against after refactoring.
