# Command Reference

All commands run from the project root (`Sample Application/`).
They use the virtualenv directly (`.venv/bin/python`), so activating it is optional. To activate it once per terminal: `source .venv/bin/activate`, then drop the `.venv/bin/` prefix.

---

## 1. One-time setup

### Create the virtualenv and install dependencies
```bash
python3 -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements.txt
```
- Creates an isolated Python environment in `.venv/`.
- Installs the **CPU-only** build of PyTorch first (~200MB instead of ~2GB for the CUDA build, since there is no GPU).
- Then installs everything else: Groq SDK, sentence-transformers, psycopg + pgvector, Streamlit, rank-bm25.
- Low on disk? Add `--no-cache-dir` to skip pip's download cache.

### Create the Postgres database (needs sudo)
```bash
sudo -u postgres psql -c "CREATE USER rag_user WITH PASSWORD 'rag_pass';" -c "CREATE DATABASE rag_learning OWNER rag_user;"
sudo -u postgres psql -d rag_learning -c "CREATE EXTENSION IF NOT EXISTS vector;"
```
- Creates a DB user and a database for this project.
- Enables the `pgvector` extension, which adds the `vector` column type and the `<=>` cosine-distance operator.

### Configure secrets and settings
```bash
cp .env.example .env
```
Then edit `.env`:

| Variable | Purpose |
|---|---|
| `GROQ_API_KEY` | Your Groq API key (never put it in `.env.example`) |
| `GROQ_MODEL` | LLM used to generate answers |
| `GROQ_JUDGE_MODEL` | Optional: LLM used as the eval judge (e.g. `openai/gpt-oss-120b`); defaults to `GROQ_MODEL` |
| `DATABASE_URL` | Postgres connection string |

Other knobs (chunk size, top-k, retrieval mode, reranker…) live in [rag/config.py](rag/config.py).

---

## 2. Build the index (ingest)

```bash
.venv/bin/python -m rag.ingest
```
- Reads every `.md` / `.txt` file in `data/raw/`.
- Splits them into chunks using the strategy in config (`CHUNKING`, default `structure`).
- Embeds each chunk with `bge-small-en-v1.5` (downloads ~130MB on first run).
- **Drops and recreates** the `chunks` table (vector + full-text columns, HNSW + GIN indexes) and records the build settings in `index_meta`.
- Prints chunk count and tokens per chunk (avg, max, and how many exceed 512 — those get silently truncated by the embedder/reranker).
- Run it again whenever you add/change documents or change chunk settings.
- Use `-m` (module mode): `python rag/ingest.py` fails with `ModuleNotFoundError: rag`.

### Chunking options
```bash
.venv/bin/python -m rag.ingest --chunking structure --max-tokens 400            # default
.venv/bin/python -m rag.ingest --chunking structure --max-tokens 400 --no-headers
.venv/bin/python -m rag.ingest --chunking fixed_words --size 300 --overlap 50    # old baseline
```
| Flag | Meaning |
|---|---|
| `--chunking` | `structure`: one chunk per markdown section; code blocks and paragraphs never cut; sized in tokens. `fixed_words`: N words with overlap, ignores structure |
| `--max-tokens` | structure: token budget per chunk (keep well under 512) |
| `--no-headers` | structure: don't prepend `Section: Doc > Heading` to each chunk |
| `--size` / `--overlap` | fixed_words: words per chunk / overlapping words |

You can also re-index from the UI sidebar (Index → Chunking).

**Note:** evals run against whatever index is currently built — re-ingest before comparing chunking strategies.

---

## 3. Ask questions

### Command line
```bash
.venv/bin/python ask.py "What is a closure in JavaScript?"
```
- Runs the full pipeline with the defaults from `config.py` (currently hybrid retrieval + MiniLM reranker + grounded prompt).
- Prints the retrieved chunks with scores, the answer, per-stage timings (seconds) and token usage.
- The query is logged to `logs/rag.log` and `logs/queries.jsonl`.

### Testing UI (Streamlit)
```bash
.venv/bin/streamlit run app.py
```
- Opens http://localhost:8501.
- **Sidebar → Dev Tools** overrides settings per query without touching code:
  - **Mode:** Full RAG, or Retrieval only (no LLM call, no tokens spent).
  - **Top-K, Retrieval strategy** (dense / lexical / hybrid), **lexical backend** (bm25 / pg_fts), **Reranker** (off / MiniLM / bge-v2-m3), **Dynamic top-k** + margin (shows "sent N of up to K chunks").
  - **Prompt style** (naive / grounded — switching loads that style's system prompt into the editor), **model, temperature, max tokens, system prompt.**
  - **Index:** stats, plus re-index with a new chunk size/overlap (replaces the index for everyone).
  - **Reset to defaults.**
- Each answer shows timings, tokens, its **sources** (cited passages, 📌 on the chunk list), retrieved chunks (with dense/lexical ranks and reranker movement), the exact prompt sent to the LLM, and the settings used.
- **Query log** tab: the last 100 queries from `logs/queries.jsonl`.
- Stop with `Ctrl+C`.

---

## 4. Evaluation

Golden set: [evals/golden.jsonl](evals/golden.jsonl) (28 questions; ground truth = evidence text, so it survives re-chunking).

### Retrieval-only eval (fast, free)
```bash
.venv/bin/python -m evals.run --label my-experiment --retrieval-only
```
- No LLM calls; finishes in seconds.
- Reports Recall@5, Hit@1/3/5, MRR, P50/P95 latency, a per-question-type breakdown, and the failures.
- Use this for every quick experiment.

### Full eval (generation + LLM judge)
```bash
.venv/bin/python -m evals.run --label my-experiment --judge-model openai/gpt-oss-120b
```
- Also generates an answer per question and has a judge LLM grade it: **faithfulness**, **correctness**, **abstention** on unanswerable questions, and **false abstention**.
- Citation metrics (grounded prompt): **citation_rate** (answers with ≥1 `[n]`), **citation_support** (a cited passage really contains the evidence), **invalid_citations** (cites a passage that wasn't provided).
- Takes ~15 min on the Groq free tier (8k tokens/min per model). The script waits on rate limits and retries network errors, both outside the timed calls; a question that still fails is skipped and counted.
- Use a judge model different from `GROQ_MODEL`: less self-grading bias, and Groq rate limits are per model.

### Flags
| Flag | Meaning | Example |
|---|---|---|
| `--label` | **Required.** Experiment name used in results files | `--label hybrid+minilm` |
| `--retrieval` | `dense` / `lexical` / `hybrid` | `--retrieval hybrid` |
| `--lexical-backend` | `bm25` / `pg_fts` | `--lexical-backend pg_fts` |
| `--reranker` | Cross-encoder model, or `none` | `--reranker BAAI/bge-reranker-v2-m3` |
| `--dynamic-k` / `--no-dynamic-k` | With a reranker: send only chunks within `--margin` of the best score (min 1, max top-k) | `--no-dynamic-k` |
| `--margin` | Dynamic-k score margin (reranker score units; 6.0 tuned for MiniLM) | `--margin 4` |
| `--prompt-style` | `naive` (baseline) / `grounded` (only-from-context + `[n]` citations) | `--prompt-style naive` |
| `--top-k` | Chunks passed to the LLM | `--top-k 3` |
| `--model` | Generation model | `--model openai/gpt-oss-20b` |
| `--judge-model` | Judge model | `--judge-model openai/gpt-oss-120b` |
| `--retrieval-only` | Skip generation + judge | |
| `--types` | Only these question types (comma-separated) | `--types exact_term,hinglish` |
| `--limit` | Only the first N questions (smoke test) | `--limit 3` |
| `--golden` | Different golden set file | `--golden evals/my_set.jsonl` |

Question types: `factual`, `paraphrase`, `exact_term`, `multi_hop`, `hinglish`, `vague`, `unanswerable`.

### Common experiment recipes
```bash
# Compare retrieval strategies (no reranker)
.venv/bin/python -m evals.run --label dense       --retrieval dense   --reranker none --retrieval-only
.venv/bin/python -m evals.run --label bm25        --retrieval lexical --lexical-backend bm25 --reranker none --retrieval-only
.venv/bin/python -m evals.run --label hybrid      --retrieval hybrid  --reranker none --retrieval-only

# Compare rerankers
.venv/bin/python -m evals.run --label rr-minilm   --reranker cross-encoder/ms-marco-MiniLM-L-6-v2 --retrieval-only
.venv/bin/python -m evals.run --label rr-bge-m3   --reranker BAAI/bge-reranker-v2-m3 --retrieval-only   # ~13 s/query on CPU

# Dynamic top-k: fixed 5 chunks vs score-margin cutoff
.venv/bin/python -m evals.run --label fixed-k5   --no-dynamic-k --retrieval-only
.venv/bin/python -m evals.run --label dynk-m4    --margin 4     --retrieval-only

# Compare prompts (same retrieval)
.venv/bin/python -m evals.run --label naive    --prompt-style naive    --judge-model openai/gpt-oss-120b
.venv/bin/python -m evals.run --label grounded --prompt-style grounded --judge-model openai/gpt-oss-120b

# Quick sanity check of the full pipeline (3 questions)
.venv/bin/python -m evals.run --label smoke --limit 3 --judge-model openai/gpt-oss-120b
```

### Where results go
| File | Content |
|---|---|
| `evals/results/<timestamp>_<label>.json` | Full details: settings, index info, summary, per-question rows (answer, retrieved chunks, judge verdict) |
| `evals/results/history.csv` | One summary row per run — compare experiments here |

```bash
column -s, -t < evals/results/history.csv | less -S     # view history as a table
```

---

## 5. Logs

| File | Content |
|---|---|
| `logs/rag.log` | Human-readable events: ingest, every query (mode, retrieval, model, time, tokens), eval summaries, full error tracebacks. Rotates at 5MB. |
| `logs/queries.jsonl` | One JSON trace per UI/CLI query: settings, retrieved chunk IDs + scores + ranks, answer, timings, tokens. Eval runs are **not** logged here. |

```bash
tail -f logs/rag.log                          # follow events live
tail -n 1 logs/queries.jsonl | python3 -m json.tool   # inspect the latest query trace
grep ERROR logs/rag.log                       # find failures
```

---

## 6. Troubleshooting

| Problem | Fix |
|---|---|
| `GROQ_API_KEY missing` / `DATABASE_URL missing` | Create `.env` from `.env.example` and fill it in |
| `ModuleNotFoundError: rag` | Run from the project root with `-m`: `python -m rag.ingest` |
| `relation "chunks" does not exist` | Run ingest first |
| First query is slow (~4 s) | Model loading (cold start); the UI and evals warm up the models at start |
| Eval prints `rate-limited, waiting…` | Normal on the free tier; it waits and continues |
| `No space left on device` | Free disk space; use `pip install --no-cache-dir` |
| List models available on your Groq key | `.venv/bin/python -c "from rag.pipeline import list_models; print(list_models())"` |
