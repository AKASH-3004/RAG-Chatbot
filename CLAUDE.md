# CLAUDE.md

Hands-on project for learning production RAG. Every change is measured with the eval harness.

## Code rules
- **Reuse before you create.** Before adding a new file, check whether an existing module can take the change. New files only for a genuinely new responsibility.
- **Keep repeated code to a minimum.** One implementation per concern (e.g. one LLM client in `rag/llm.py`, one storage layer in `rag/store.py`); callers share it instead of copying it.
- Match the surrounding style: small functions, comments explain *why*, settings live in `rag/config.py` (secrets / provider choices in `.env`).
- Runtime knobs go through `RagSettings` so the UI, the API and the evals override the same thing.

## Workflow rules
- Measure every pipeline change: `--retrieval-only` evals for quick checks, full eval (with `--judge-model`) before changing a default. Read the failures, not just the averages.
- Schema changes go through **Alembic migrations** (`migrations/versions/`), never ad-hoc `CREATE TABLE` in code.
- Keep docs in sync with code:
  - `COMMANDS.md` — every command and flag.
  - `LEARNINGS.md` — results and findings (English).
  - API: endpoint/model descriptions in `api.py` are the Swagger docs; update them with every API change and re-export `docs/openapi.json`.

## Layout
- `rag/` — pipeline: `config`, `llm` (provider-agnostic chat), `store` (vector-store backends), `retrieval`, `reranker`, `context`, `prompts`, `chunking`, `ingest`, `pipeline`.
- `app.py` — Streamlit testing UI · `api.py` — FastAPI (Swagger at `/docs`) · `ask.py` — CLI.
- `evals/` — golden set, metrics, LLM judge, runner · `migrations/` — Alembic.
