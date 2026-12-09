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
- **Log through `rag.logger.get_logger(name)`,** never `print` or a bare `logging` call: the
  name picks the file (`_CATEGORIES`) and the handler applies PII redaction. Structured
  keywords (`log.info("query", top_k=5)`) are preferred over formatting into the message.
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
  - `README.md` — the repo's entry point: what it is, a Docker quick-start, the doc map. Keep its
    commands, ports and file paths true to the code — a README that has drifted is worse than none.
  - `COMMANDS.md` — every command and flag.
  - `LEARNINGS.md` — results and findings (English).
  - API: endpoint/model descriptions in `api.py` are the Swagger docs; update them with every API
    change and re-export `docs/openapi.json`.
- **An audit checks two things, not one: that what exists is correct, *and* that what should
  exist does.** A "claims that drifted" pass only catches wrong statements; it is blind to a
  missing artefact (a `README.md` that was never written, an endpoint with no test, a config knob
  with no default). Before signing off, also run the presence check: the standard project files
  are here (README, LICENSE where relevant), every public endpoint has a test, every documented
  flag exists. A missing thing never shows up in a diff, so it must be looked for on purpose.

## API rules
Every endpoint, without exception.

**Response contract** — one shape, so a client writes one parser:
- Success: `return http.success(data, request)` → `{"ok": true, "data": ..., "meta": {...}}`.
  Never return a bare dict or model from a route.
- Failure: raise, and let `rag/http.py` shape it → `{"ok": false, "error": {...}}` with RFC 9457
  field names. Register a new domain exception in `http.install(..., unexpected_handlers=...)`
  rather than catching it in the route.
- `error.type` is a **stable slug** clients branch on; `error.detail` is prose that may change.
  Adding a new `type` is an API change — document it.
- Every response carries a `request_id`, in the body and the `X-Request-Id` header. An incoming
  one is reused so a single id follows a request across services.

**Validation and sanitisation** — at the edge, in Pydantic, not inside handlers:
- Constrain every field that can be constrained: `min_length`, `max_length`, `ge`/`le`, `Literal`
  for closed sets, `HttpUrl` for URLs. An unconstrained `str` is an incident waiting to happen.
- Validate *size* before doing work: upload limits, page/row limits, `top_k` bounds. Reject early
  with 413/422 rather than running out of memory mid-request.
- Treat every external string as hostile: never interpolate it into SQL, a shell command, a file
  path or a prompt without validating it first (see `rag/sheets/sql.py` for the SQL case).
- Normalise before storing or hashing (strip whitespace, case-fold where it is not significant),
  so the same input does not produce two cache entries or two records.

**Error handling:**
- Never let an internal detail reach a client: no tracebacks, SQL, file paths, hostnames or
  credentials. The handler logs the traceback with the request id; the client gets the id.
- Pass an upstream failure's *meaning* through, not a flat 500: a provider 429 stays a 429 with
  its `retry-after`, so clients back off correctly.
- A failing optional dependency degrades, never fails the request (the cache is the model: it
  logs once and returns a miss).
- Report *all* validation errors at once, not the first one.

**Edge cases to handle deliberately,** and to name in a test when you do: empty input, input at
and over the limit, missing optional sections, duplicate submissions (make writes idempotent),
concurrent requests touching the same resource, an upstream that is slow rather than down
(set timeouts), and a partially-complete result (say what succeeded).

**Long work does not belong in a request.** Anything measured in seconds (ingestion, re-indexing,
bulk downloads) returns `202 Accepted` with a job id and runs on a Celery worker (`rag/tasks.py`);
the client polls `/jobs/{id}`. A request handler should not outlive a sensible HTTP timeout.

**Handling uploads and fetched files:**
- Stream to disk with a size cap; never `await upload.read()` a whole file a caller controls.
- Sanitise any filename that comes from outside (`safe_filename`): it becomes a document's
  `source`, so it must be a plain name that cannot escape its directory.
- Check size twice for a download: the declared `Content-Length` *and* the bytes arriving.
- Stage uploads under a collision-proof name, but keep the **user's** name as the document's
  identity — the staged name is an implementation detail and must not appear in results.
- Delete a source file only after the write it feeds has committed; a failed ingest must leave it
  for a retry. Clean up staged files when a request is rejected.

## Layout
- `rag/` — pipeline: `config`, `settings` (RagSettings: one declaration the API, CLI and UI
  generate themselves from), `llm` (provider-agnostic chat), `store` (vector-store backends),
  `cache` (shared Redis query cache), `loaders` (any format → Markdown), `chunking`, `embedder`,
  `retrieval`, `reranker`, `context`, `prompts` (also the user-facts preamble — labelled,
  unnumbered and character-bounded, because a citable fact would break the grounded prompt's own
  rule 1 from the inside),
  `embedder` (also holds the nearest-set classifiers, which use no word list in any language —
  `is_smalltalk`, `depends_on_history`, `restates_topic`; all share `_anchor_vectors`),
  `ingest` (also scans documents for injected instructions — see `scan_for_injection`), `pipeline`,
  `memory` (conversation state: the verbatim window, the rolling summary, session lifecycle —
  Postgres is the record, Redis the hot read; also the two worker-only halves, `extract_facts` and
  `fold_summary`, with the claiming queries they need — neither may be called from a request),
  `facts` (the semantic tier: durable facts per *user*, superseded via validity windows rather
  than overwritten — facts are context for a prompt, never citable evidence; read back by
  `pipeline._load_facts` and folded into the cache key, since the same question from two users
  with different facts has two different answers; `all_of`/`forget` serve the privacy endpoints,
  which show superseded facts a prompt never sees),
  `logger` (structlog: one directory per day, `app`/`db`/`celery` files, PII redacted —
  see `redact`, `category`, `capture_library_logs`).
- `rag/sheets/` — spreadsheets: `etl` (workbook → clean DataFrames), `store` (→ Postgres),
  `markdown` (→ sheet cards for the index), `sql` (text-to-SQL + routing).
- `rag/http.py` — the HTTP response contract (success/error envelopes, request ids, handlers,
  and the browser-facing hardening: CORS as an opt-in allow-list, never `*`, plus the
  security headers — all of which constrain a browser only and authenticate nobody).
- `rag/ratelimit.py` — admission control: *our* limit on *our* callers (IP + device buckets
  in Redis, fail-open), as distinct from the provider's limit on us, which
  `rag.llm.describe_failure` classifies. Both end as 429, and a client must be able to tell
  them apart: `provider_quota_exhausted` will not clear by retrying.
- `rag/tasks.py` — Celery tasks: ingestion (upload and bulk-URL jobs) on demand, and the
  `memory_sweep` beat task (fact extraction, the summary fold, pruning) on a schedule.
- `app.py` — Streamlit testing UI · `api.py` — FastAPI (Swagger at `/docs`) · `ask.py` — CLI.
- `evals/` — `run` (the loop; an item with `turns` is a *conversation*, run in order in one
  session by `evaluate_conversation`), `scoring` (metrics), `report` (terminal output), `storage`
  (JSON + history.csv), `judge`, `metrics` (incl. `memory_scores` — `followup_resolved`,
  `rewrite_missed` vs `rewrite_declined`, `context_leaked`; and `fact_scores` — `fact_recalled`
  plus five must-be-0 metrics, all scored on the preamble that was *sent*, not on the store),
  golden sets (an item with `sessions` is a *user*, run across sessions by
  `evaluate_personalization`, which refuses a retrieval-only run), `corpora/` + `attacks/`
  (documents a golden set needs indexed, loaded by `temporary_corpus`) · `migrations/` — Alembic.
- `tests/` — characterization tests + `baselines/` to diff evals against after refactoring.
- `Dockerfile` + `docker-compose.yml` + `docker/init-db.sql` — the whole stack. One image for
  every Python service (they differ only by `command`); `migrate` runs Alembic once before the
  rest start; `beat` is its own service, never `worker -B`. Logs go to the `app-logs` volume, not
  to stdout — `docker compose logs worker` is empty by design (see COMMANDS.md §0).
  Installs with **`uv`**, so `VIRTUAL_ENV` must be set and there is no `pip` in the image.
- `requirements.txt` — runtime · `requirements-dev.txt` — pytest + ruff, deliberately **not** in
  the image. One LLM client (`rag/llm.py`, OpenAI-compatible — ~60 lines of client, the rest
  `describe_failure`) covers every provider
  this project uses; LiteLLM was measured and rejected — see COMMANDS.md §0b before reaching for
  it, and revisit only for a provider that is *not* OpenAI-shaped.
