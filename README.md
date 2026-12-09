# RAG Chatbot — production retrieval-augmented QA

A question-answering system over your own documents (PDF, Word, Markdown, spreadsheets). Every
answer is grounded in retrieved passages and carries its sources, so a confident wrong answer is
designed to be impossible. Built as a hands-on study of what *production* RAG actually takes —
every pipeline change is measured with an eval harness, not guessed at.

> **Status:** a learning project, deliberately taken to production quality (containerised, tested,
> measured, hardened). Two things are known prerequisites before it holds real data:
> **authentication/authorisation** and **secret management** — see the Deployment & Scaling
> document.

## What it does

- **Grounded answers with citations** — retrieval → rerank → a grounded prompt whose rules hold
  against a prompt-injection attack set; the model answers only from what was retrieved.
- **Any mixed library** — PDFs, `.docx`, `.md`, `.txt` and spreadsheets, all normalised to
  Markdown before chunking. Spreadsheets also get a text-to-SQL path.
- **Conversational memory** — a verbatim window plus a rolling summary, with follow-up
  resolution ("and what about X?") against earlier turns.
- **Durable per-user facts** — remembered across sessions, superseded via validity windows,
  erasable for privacy. Facts are context for a prompt, never citable evidence.
- **Multilingual** — classifiers and the prompt generalise across languages rather than
  enumerating words in any one.

## Quick start (Docker — the whole stack in one command)

```bash
cp .env.example .env            # then put a real GROQ_API_KEY in it
docker compose up -d --build    # Postgres, Redis, migrations, API, worker, beat, UI
docker compose run --rm ingest  # build the index from data/raw (first run only)
```

Then open:
- **API + Swagger docs** — <http://localhost:8000/docs>
- **Testing UI (Streamlit)** — <http://localhost:8501>

Running against your own Python instead of Docker, or the full command reference, is in
[`COMMANDS.md`](COMMANDS.md).

## Architecture at a glance

```
ingest → chunk → embed → store          query → retrieve → rerank → context → prompt → LLM
  (loaders)      (pgvector/pinecone)       (vector + BM25)            (grounded, cited)
```

| Service | What it is | Port |
|---|---|---|
| `api` | FastAPI — the HTTP API, Swagger at `/docs` | **8000** |
| `ui` | Streamlit — a testing UI | **8501** |
| `worker` | Celery — ingestion jobs and the memory sweep | — |
| `beat` | Celery scheduler — fires the memory sweep | — |
| `postgres` | pgvector — vectors, conversations, facts, sheet tables | internal |
| `redis` | query cache, Celery broker and results | internal |

The pipeline lives in [`rag/`](rag/); each module owns one stage. `app.py` is the UI, `api.py` the
HTTP API, `ask.py` the CLI. See the layout section of [`CLAUDE.md`](CLAUDE.md) for the module map.

## Documentation

| Document | For whom | What's in it |
|---|---|---|
| [`COMMANDS.md`](COMMANDS.md) | Anyone running it | Every command and flag — setup, ingest, ask, tests, evals, jobs |
| [`CLAUDE.md`](CLAUDE.md) | Contributors | Code rules, the module layout, the API response contract |
| [`LEARNINGS.md`](LEARNINGS.md) | Readers of the study | The findings journal — what was measured and what it changed |
| [`docs/01-business-overview.pdf`](docs/) | Non-technical readers | What it is, where it fits, what it costs |
| [`docs/02-technical-design.pdf`](docs/) | Engineers | How the pipeline, memory and API are built |
| [`docs/03-deployment-and-scaling.pdf`](docs/) | Operators | How it runs in production and grows with demand |
| [`docs/openapi.json`](docs/openapi.json) | API clients | The OpenAPI schema (also served live at `/docs`) |

## Development

```bash
.venv/bin/python -m pytest        # the test suite (characterisation + regression)
.venv/bin/ruff check .            # lint
```

Schema changes go through Alembic migrations (`migrations/versions/`). Pipeline changes are
measured with the eval harness in [`evals/`](evals/) before a default is changed — read the
failures, not just the averages. The full workflow rules are in [`CLAUDE.md`](CLAUDE.md).

## Configuration

Settings live in [`rag/config.py`](rag/config.py); secrets and provider choices go in `.env`
(copy [`.env.example`](.env.example)). Runtime knobs are declared once in `RagSettings`, which the
API, CLI and UI all generate themselves from — so one change overrides the same thing everywhere.

## Tech stack

Python · FastAPI · Streamlit · Celery · PostgreSQL + pgvector · Redis · sentence-transformers ·
an OpenAI-compatible LLM client (Groq by default, any provider via `base_url`) · Docker Compose.
