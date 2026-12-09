import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "raw"
# Every source converted to Markdown is written here too — open these files to debug a conversion
PROCESSED_DIR = ROOT / "data" / "processed"
IMAGE_CACHE_DIR = ROOT / "data" / ".cache" / "images"

# Delete an uploaded file once its chunks are committed. The converted Markdown is kept in
# PROCESSED_DIR, so the upload is a transfer artefact rather than the system of record.
DELETE_AFTER_INGEST = True

# ---- Background jobs (Celery) ----
# Reuses the Redis that backs the cache, on a different database so a cache flush cannot drop jobs
CELERY_BROKER_URL = os.getenv("CELERY_BROKER_URL", "redis://localhost:6379/1")
CELERY_RESULT_BACKEND = os.getenv("CELERY_RESULT_BACKEND", "redis://localhost:6379/2")
JOB_RESULT_TTL_S = 24 * 3600          # how long a finished job's result stays pollable
JOB_TIME_LIMIT_S = 1800               # a stuck ingest is killed rather than holding a worker
# Upload limits, enforced on both the declared size and the bytes that actually arrive
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(50 * 1024 * 1024)))
MAX_UPLOAD_FILES = 20
MAX_URLS_PER_JOB = 50
DOWNLOAD_TIMEOUT_S = 60
# Bulk-URL fetches reach out to a host the caller chose, so they are an SSRF vector: a link
# that resolves to a private, loopback, link-local or cloud-metadata address could make the
# worker fetch our own internal services. `_download` rejects those ranges after DNS *and*
# after every redirect, and pins the connection to the IP it validated (DNS-rebinding defence).
# Set to False only for a deployment with no internal network to protect (e.g. a laptop demo).
BLOCK_PRIVATE_DOWNLOAD_HOSTS = os.getenv("BLOCK_PRIVATE_DOWNLOAD_HOSTS", "true").lower() != "false"
MAX_DOWNLOAD_REDIRECTS = 5            # a redirect chain longer than this is almost certainly a loop or an attack
# Uploads are staged here until a worker has ingested them
UPLOAD_DIR = ROOT / "data" / ".uploads"

# ---- Shared query cache (Redis; falls back to no caching when unreachable) ----
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
CACHE_ENABLED = os.getenv("CACHE_ENABLED", "1") not in ("0", "false", "False")
CACHE_TTL_S = int(os.getenv("CACHE_TTL_S", "3600"))   # answers go stale after a re-ingest anyway
CACHE_TIMEOUT_S = 1.0                                 # never let a slow cache delay a query
# Reuse a cached answer when a new question is this similar (cosine, same embedding model as
# retrieval). Measured on this corpus: real paraphrases score 0.914-0.977, while questions that
# look alike but need different answers ("var vs let scope" / "...hoisting", two SKUs, two Sev-1
# policies) top out at 0.872. 0.93 sits in that gap with margin. Re-measure for another corpus —
# too low and the cache confidently answers the wrong question.
SEMANTIC_CACHE = False                                # opt-in: wrong reuse is worse than a miss
SEMANTIC_THRESHOLD = 0.93
SEMANTIC_MAX_QUESTIONS = 500                          # per settings+index scope; every lookup scans it

# The SDK's own default read timeout is 600 s, which with retries means one request can outlive
# any sensible HTTP timeout by half an hour. A generated answer that has not arrived in a minute
# is not going to be useful, and the caller has long since given up.
LLM_TIMEOUT_S = float(os.getenv("LLM_TIMEOUT_S", "60"))

# A question longer than this is rejected at the edge rather than embedded and searched. 4000
# characters is far past any real question (the longest in the golden sets is 180) and still well
# inside the embedder's window, so the limit only ever catches abuse or a client bug.
MAX_QUESTION_CHARS = int(os.getenv("MAX_QUESTION_CHARS", "4000"))

# ---- Rate limiting (rag/ratelimit.py; shares the Redis above) ----
# Our limit on our callers, not the provider's limit on us. There is no authentication, so a
# caller is "IP + device id"; see rag/ratelimit.py for why a forged device id cannot buy more.
RATE_LIMIT_ENABLED = os.getenv("RATE_LIMIT_ENABLED", "1") not in ("0", "false", "False")
RATE_LIMIT_WINDOW_S = int(os.getenv("RATE_LIMIT_WINDOW_S", "60"))
# 30/min is well above a human asking questions (a query takes 2-5 s, so a person sustains ~15)
# and well below a loop that can drain a day's token budget in minutes.
RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "30"))
# Per device, inside an IP. Lower than the IP ceiling: one device should not be able to consume
# the whole office's allowance, but several real devices behind one NAT still fit.
RATE_LIMIT_DEVICE_PER_MINUTE = int(os.getenv("RATE_LIMIT_DEVICE_PER_MINUTE", "15"))
# Generation costs tokens; retrieval and reads do not. Counting an answered question as several
# requests is what makes one limit cover both a chatty client and an expensive one.
RATE_LIMIT_GENERATE_COST = int(os.getenv("RATE_LIMIT_GENERATE_COST", "2"))
# Trust X-Forwarded-For only behind a proxy that sets it. Off by default: with no proxy in front,
# a client could spoof the header and get a fresh bucket per request.
RATE_LIMIT_TRUST_FORWARDED = os.getenv("RATE_LIMIT_TRUST_FORWARDED", "0") not in ("0", "false", "False")

# ---- Browser-facing hardening (rag/http.py) ----
# An allow-list of origins whose JavaScript may call this API, comma-separated. Empty means no
# CORS headers at all, which is correct when there is no browser client on another origin: the
# Streamlit UI calls the pipeline in-process, not across origins. Never set this to "*" — that
# tells every site on the internet it may call this API from a visitor's browser.
CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()]
# Browser-directed headers (nosniff, frame-deny, CSP, HSTS over HTTPS). On by default: they cost
# nothing for a JSON API and they only ever constrain a browser.
SECURITY_HEADERS_ENABLED = os.getenv("SECURITY_HEADERS_ENABLED", "1") not in ("0", "false", "False")

# ---- Conversational memory (rag/memory.py) ----
# Off by default until the conversation evals clear the gate in the plan: a follow-up that resolves
# to the wrong thing is worse than one that does not resolve at all.
MEMORY_ENABLED = os.getenv("MEMORY_ENABLED", "0") not in ("0", "false", "False")
# Turns kept verbatim in the prompt. Older ones survive only through `conversations.summary`.
MEMORY_WINDOW_TURNS = int(os.getenv("MEMORY_WINDOW_TURNS", "6"))
# Three separate timers, because "this conversation is over", "this session has run too long" and
# "delete this data" are three different questions:
#   idle     — conversation boundary. 5 min follows support-chatbot practice (vendors sit at 5-15;
#              ServiceNow closes at 6). Short enough to cut a real conversation, which is why
#              crossing it keeps `previous_session_id` and expiry is soft rather than absolute.
#   absolute — caps a session the user never goes idle in; a day-long tab is not one conversation.
#   ttl      — when turns are actually deleted. Far longer than the idle timeout on purpose:
#              ending a conversation and erasing it are not the same act.
MEMORY_IDLE_TIMEOUT_S = int(os.getenv("MEMORY_IDLE_TIMEOUT_S", "300"))
MEMORY_ABSOLUTE_MAX_S = int(os.getenv("MEMORY_ABSOLUTE_MAX_S", str(4 * 3600)))
MEMORY_TTL_S = int(os.getenv("MEMORY_TTL_S", str(7 * 24 * 3600)))
# Rewriting a follow-up into a standalone question costs one LLM call: measured at 160 ms median
# (143-786 ms over 12 calls) against a 1.4 s p50, so ~12% — and only on turns the gate flags.
# On timeout retrieval uses the original question, which is always a valid query.
#
# 2.5 s, not the 1.0 s this started as. 1.0 s looked generous against an early 371 ms p95, but the
# first full eval run measured 2.2-4.2 s per rewrite and rejected 6 of 7 *valid* rewrites. The
# fallback held (followup_resolved stayed 1.000 on the raw questions), which is the point of having
# one — but a timeout that fires on ordinary jitter is measuring the provider, not a stall.
#
# Re-measured back-to-back on an otherwise idle machine, the spread is the provider's own:
# 0.15, 0.15, 0.18, 0.45, 0.82, 0.90, 2.25, >2.5 s over 8 identical calls. A hosted free tier is
# simply this variable, so the knob has to clear the jitter and still catch a real stall. Raising
# it is nearly free because it is an upper bound, not a cost: the median rewrite stays ~0.2 s.
MEMORY_REWRITE_TIMEOUT_S = float(os.getenv("MEMORY_REWRITE_TIMEOUT_S", "2.5"))
# A standalone question is the original with its references spelled out, so this is generous.
# Capping it also bounds the latency: there is nothing useful past a question's length.
MEMORY_REWRITE_MAX_TOKENS = 80
MEMORY_SUMMARY_MAX_WORDS = 120
# How much history the rewriter is shown. A rewrite only needs the last exchange or two to resolve
# a reference; more history makes it likelier to pull in a stale topic.
MEMORY_REWRITE_HISTORY_CHARS = 1200

# ---- Long-term memory: durable facts per user (the semantic tier) ----
# How many live facts are read back for a user, newest first. A cap because a long-running user's
# facts must never crowd out the retrieved passages, which are the only thing an answer may
# actually be built from — and newest-first means the thing dropped to fit is the oldest.
MEMORY_MAX_FACTS = int(os.getenv("MEMORY_MAX_FACTS", "20"))
# A fact is one short sentence about the user. The cap is a storage guard, not a style rule: an
# extraction that returns a paragraph has summarised the conversation instead of stating a fact.
MEMORY_FACT_MAX_CHARS = 200
# The preamble's hard budget. MEMORY_MAX_FACTS * MEMORY_FACT_MAX_CHARS is 4000 chars (~1000
# tokens), against a measured 344-504 tokens of actual passages per query — so the two caps
# together still allow facts to outweigh the evidence 2-3x. This is the one that prevents it:
# ~150 tokens, enough for a dozen ordinary one-line facts and never more than half the context.
MEMORY_FACTS_MAX_CHARS = 600
# At most this many facts are taken from one conversation. Extraction that returns more has started
# transcribing the chat rather than distilling it, and the cap keeps one talkative session from
# filling a user's whole budget (MEMORY_MAX_FACTS) in a single sweep.
MEMORY_FACTS_PER_SESSION = 8
# How much of a conversation the extractor is shown. Unlike the rewriter's 1200 (which wants only
# the last exchange), extraction wants the *whole* conversation — the full chat is what
# disambiguates a preference a single turn states ambiguously. Capped so a long session cannot
# build an unbounded prompt.
MEMORY_EXTRACT_HISTORY_CHARS = 8000
# Extraction is a worker's job, so a slow provider costs a delayed fact, not a delayed answer:
# this is far looser than MEMORY_REWRITE_TIMEOUT_S, and exists only to stop a stall from holding
# a worker slot forever.
MEMORY_EXTRACT_TIMEOUT_S = float(os.getenv("MEMORY_EXTRACT_TIMEOUT_S", "30"))

# ---- The background sweep (rag/tasks.py: fact extraction + the summary fold) ----
# How often the beat sweep runs. Shorter than MEMORY_IDLE_TIMEOUT_S would just re-check sessions
# that cannot yet be eligible; much longer delays a returning user's personalisation.
MEMORY_SWEEP_INTERVAL_S = int(os.getenv("MEMORY_SWEEP_INTERVAL_S", "300"))
# Sessions claimed per sweep. A bound, not a target: one run must not pull an unbounded backlog
# into a single task, because each session claimed is an LLM call the task then has to make.
MEMORY_SWEEP_BATCH = int(os.getenv("MEMORY_SWEEP_BATCH", "20"))

# ---- Latency & cost ----
# Query-embedding cache: the same question is embedded once (see rag/embedder.embed_query)
EMBED_CACHE_SIZE = 512
# Verify cited sentences against their passages after generation (local word-overlap check)
VERIFY_ANSWERS = True

# Run dense and lexical retrieval concurrently. Barely measurable against a local Postgres
# (~0.4 ms); the win is with a remote vector store, where each call is tens of milliseconds.
PARALLEL_RETRIEVAL = True

# Skip the reranker when dense and lexical retrieval already agree on the best chunk
SELECTIVE_RERANK = True

# ---- Spreadsheets (.xlsx): pandas ETL -> Postgres `sheets` schema + text-to-SQL ----
# Read-only Postgres URL used for text-to-SQL; falls back to DATABASE_URL (less safe).
SHEETS_DB_URL = os.getenv("SHEETS_DB_URL")
# Sheets with at most this many rows are also indexed row by row (so lookups work via retrieval)
SHEET_ROW_CHUNKS = 50
SQL_ROW_LIMIT = 100          # max rows returned by a generated query
SQL_TIMEOUT_MS = 5000        # statement_timeout for generated queries
# Route aggregation-style questions to text-to-SQL instead of retrieval
SQL_ROUTING = True

# Answer greetings and pleasantries from a fixed reply instead of running the pipeline. Measured
# before this existed: 12 small-talk turns cost 11,751 prompt tokens and 42.5 s, and 8 of them
# were answered "I don't know based on the provided documents" — including "Who are you?" and
# "Namaste, kaise ho?". Detection is multilingual by construction (rag.embedder.is_smalltalk).
SMALLTALK_ROUTING = True

# ---- Images inside PDF/DOCX: "none" | "ocr" (Tesseract, local) | "vision" (+ vision-LLM description) ----
VISION_MODEL = os.getenv("VISION_MODEL")  # must accept image input, e.g. qwen/qwen3.8-27b on Groq
IMAGE_MODE = os.getenv("IMAGE_MODE") or ("vision" if VISION_MODEL else "ocr")
# ---- Vector store: "pgvector" (Postgres) or "pinecone" — switch in .env ----
VECTOR_STORE = os.getenv("VECTOR_STORE", "pgvector")
DATABASE_URL = os.getenv("DATABASE_URL")
TABLE = "chunks"
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX = os.getenv("PINECONE_INDEX", "rag-learning")
PINECONE_HOST = os.getenv("PINECONE_HOST")  # only for Pinecone Local (e.g. http://localhost:5080)
PINECONE_CLOUD = os.getenv("PINECONE_CLOUD", "aws")
PINECONE_REGION = os.getenv("PINECONE_REGION", "us-east-1")

# ---- LLM: any OpenAI-compatible API — switch with LLM_PROVIDER in .env ----
LLM_PROVIDERS = {  # name: (base URL, env var that holds the API key)
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "openai": (None, "OPENAI_API_KEY"),
    "custom": (os.getenv("LLM_BASE_URL"), "LLM_API_KEY"),  # Ollama, vLLM, Azure-compatible gateways...
}
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq")
if LLM_PROVIDER not in LLM_PROVIDERS:
    raise SystemExit(f"LLM_PROVIDER={LLM_PROVIDER!r} — expected one of {list(LLM_PROVIDERS)}")
LLM_BASE_URL, LLM_KEY_ENV = LLM_PROVIDERS[LLM_PROVIDER]
LLM_API_KEY = os.getenv(LLM_KEY_ENV)
# GROQ_* names are still read so older .env files keep working
LLM_MODEL = os.getenv("LLM_MODEL") or os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
# LLM-as-judge for evals; a different model than LLM_MODEL reduces self-grading bias
JUDGE_MODEL = os.getenv("JUDGE_MODEL") or os.getenv("GROQ_JUDGE_MODEL") or LLM_MODEL

# Local CPU embedding model (384-dim, max 512 tokens)
# Any sentence-transformers model. The vector store is sized from whatever this model reports
# (rag.embedder.embedding_dim), so changing it needs `alembic upgrade head` + a re-ingest.
# Multilingual by default: bge-small-en-v1.5 cannot retrieve from a document in another
# language at all. Measured on evals/golden_multilingual.jsonl with the multilingual reranker,
# cross_language_hit 0.250 -> 0.750 and recall@5 0.812 -> 0.938, with same_language_hit
# unchanged at 1.000. Both models are 384-dim, so switching needs no schema change — but it
# does need a re-ingest, which `rag.ingest` performs.
EMBED_MODEL = os.getenv("EMBED_MODEL", "intfloat/multilingual-e5-small")
# Instruction prefixes are model-specific (bge wants an instruction on the query only, e5 wants
# "query: "/"passage: " on both), so they are derived from EMBED_MODEL in rag.embedder.prefixes.
# Set these only to override that for a model it does not know.
QUERY_PREFIX = os.getenv("QUERY_PREFIX")
PASSAGE_PREFIX = os.getenv("PASSAGE_PREFIX")

# Chunking: "fixed_words" (baseline), "structure" (markdown sections, token-sized) or "parent_child"
CHUNKING = "structure"
# fixed_words settings
CHUNK_SIZE_WORDS = 300
CHUNK_OVERLAP_WORDS = 50
# structure settings. Embedder and rerankers see max 512 tokens, and the reranker also needs room
# for the question, so stay well below that.
CHUNK_MAX_TOKENS = 400
# Prepend "Section: Doc > Heading" to every chunk (contextual chunk header)
CHUNK_HEADERS = True
# parent_child settings: children are searched, parents (CHUNK_MAX_TOKENS) are sent to the LLM
CHILD_MAX_TOKENS = 128

TOP_K = 5

# Retrieval strategy: "dense" (vectors), "lexical" (keywords), "hybrid" (both, fused with RRF)
RETRIEVAL_MODE = "hybrid"
# Keyword backend: "bm25" (Python, code-aware tokenizer) or "pg_fts" (Postgres full-text search)
LEXICAL_BACKEND = "bm25"
# Each retriever fetches this many candidates before fusion
HYBRID_CANDIDATES = 20
# RRF constant from the original paper; higher = flatter weighting across ranks
RRF_K = 60

# Cross-encoder reranker (None = off). Retrievers fetch RERANK_CANDIDATES, the reranker keeps TOP_K.
RERANKER_MODELS = (
    "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",  # ~470MB, multilingual, 27 ms/pair on CPU
    "cross-encoder/ms-marco-MiniLM-L-6-v2",        # ~90MB, ENGLISH ONLY, 23 ms/pair on CPU
    "BAAI/bge-reranker-v2-m3",                     # ~2.2GB, multilingual, slow on CPU (~13 s/query)
)
# Multilingual by default. The English-only reranker scores a correct Japanese passage at -11.1,
# below an *irrelevant* English passage at -6.5, so it discarded every cross-language answer
# retrieval found: measured on evals/golden_multilingual.jsonl, cross_language_hit 0.750 -> 0.000
# while same_language_hit stayed 1.000. The multilingual model loses nothing (pre-rerank and
# post-rerank both 0.750) for 4 ms more per pair.
RERANKER = os.getenv("RERANKER", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
RERANK_CANDIDATES = 20

# Prompt style: "naive" (baseline) or "grounded" (only-from-context + [n] citations + fixed "I don't know")
PROMPT_STYLE = "grounded"

# Dynamic top-k (needs a reranker): keep only chunks scoring within MARGIN of the best one (min 1, max TOP_K).
# Relative, because reranker scores aren't calibrated across queries (MiniLM: +10 to -11 for relevant chunks).
# The margin is in the reranker's score units, so it does NOT transfer between rerankers. MiniLM
# spread its scores over 7.40 points (-4.00 to -11.40) on the same candidates; mmarco-mMiniLMv2
# spreads them over 2.27 (-3.41 to -5.67).
#
# Swept on evals/golden_multilingual.jsonl against the multilingual reranker, where retrieval
# finds 3 of 4 cross-language answers (the pre-rerank ceiling, 0.750):
#
#   margin  recall@5  chunks  cross_language_hit
#      1.0     0.812   2.259  0.500   discards one answer retrieval had found
#      2.0     0.875   3.074  0.500   discards one
#      3.0     0.875   3.370  0.500   discards one, and saves only 13% of the context
#      6.0     0.938   3.852  0.750   keeps all three
#
# No margin below 6.0 reaches the ceiling, so dynamic-k buys nothing here: 6.0 keeps every
# candidate, which means it is effectively OFF. Left on because it only ever trims and a future
# reranker with a wider spread would make it useful again — the same shape as the RRF finding in
# `pipeline._agreed_prefix`, where fused scores were likewise too close for a margin cutoff.
DYNAMIC_K = True
DYNAMIC_K_MARGIN = float(os.getenv("DYNAMIC_K_MARGIN", "6.0"))

# Context assembly (after rerank / dynamic-k, before the prompt)
EXPAND_PARENTS = True     # parent_child index: send the parent section instead of the matched child
DEDUP = True              # drop near-duplicate chunks (word-set overlap >= 0.9)
MERGE_ADJACENT = True     # join neighbouring chunks of the same document into one passage
COMPRESS = False          # keep only the blocks of each chunk that are similar to the question
COMPRESS_MARGIN = 0.15    # cosine-similarity margin below the best block
