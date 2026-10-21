"""RAG pipeline: retrieve (dense / lexical / hybrid) -> rerank -> assemble context -> prompt -> LLM."""
import json
import time
from dataclasses import asdict, dataclass, field

from rag import config, llm
from rag.context import compress, dedup, expand_to_parents, merge_adjacent
from rag.embedder import embed_query
from rag.logger import fmt_seconds, get_logger, log_query
from rag.prompts import build_messages, parse_citations
from rag.reranker import rerank, warm_up as warm_up_reranker
from rag.retrieval import MODES, RetrievedChunk, bm25_index, dense_search, lexical_search, rrf_fuse
from rag.store import get_store

log = get_logger("pipeline")


def _opt(default, doc: str):
    return field(default=default, metadata={"doc": doc})


@dataclass
class RagSettings:
    """Runtime knobs. Defaults come from config; the UI, the API and evals override them per query.
    The `doc` on each field is also the API/Swagger description."""
    top_k: int = _opt(config.TOP_K, "Max chunks sent to the LLM.")
    retrieval: str = _opt(config.RETRIEVAL_MODE, "Retriever: dense | lexical | hybrid (dense + lexical, RRF).")
    lexical_backend: str = _opt(config.LEXICAL_BACKEND,
                                "Keyword search: bm25 (keeps symbols like ?? %) | pg_fts (pgvector store only).")
    reranker: str | None = _opt(config.RERANKER, "Cross-encoder model name, or null to disable reranking.")
    dynamic_k: bool = _opt(config.DYNAMIC_K, "With a reranker: send only chunks close to the best score.")
    dynamic_k_margin: float = _opt(config.DYNAMIC_K_MARGIN, "Dynamic-k margin, in reranker score units.")
    expand_parents: bool = _opt(config.EXPAND_PARENTS, "parent_child index: send parent sections, not children.")
    dedup: bool = _opt(config.DEDUP, "Drop near-duplicate chunks.")
    merge_adjacent: bool = _opt(config.MERGE_ADJACENT, "Join neighbouring chunks into one passage.")
    compress: bool = _opt(config.COMPRESS, "Keep only paragraphs/code blocks similar to the question.")
    compress_margin: float = _opt(config.COMPRESS_MARGIN, "Compression cosine margin; higher keeps more.")
    model: str = _opt(config.LLM_MODEL, "LLM model id (provider set by LLM_PROVIDER).")
    temperature: float = _opt(0.0, "LLM sampling temperature.")
    max_tokens: int = _opt(1024, "Max output tokens.")
    prompt_style: str = _opt(config.PROMPT_STYLE, "naive | grounded (answer only from context, [n] citations).")
    sql_routing: bool = _opt(config.SQL_ROUTING,
                             "Route aggregation questions about spreadsheets to text-to-SQL instead of retrieval.")
    system_prompt: str | None = _opt(None, "Custom system prompt; null = the prompt style's default.")


@dataclass
class RagResult:
    question: str
    answer: str | None
    chunks: list[RetrievedChunk]
    settings: RagSettings
    messages: list[dict] = field(default_factory=list)
    timings_s: dict = field(default_factory=dict)
    usage: dict = field(default_factory=dict)
    citations: dict = field(default_factory=dict)   # {"cited": [chunk_id...], "invalid": [n...]}
    route: str = "retrieval"                        # "retrieval" or "sql"
    sql: dict = field(default_factory=dict)         # text-to-SQL route: {"query": ..., "rows": [...]}


def retrieve(question: str, settings: RagSettings, timings: dict) -> list[RetrievedChunk]:
    """Runs the retriever(s) chosen in settings; records per-stage seconds into `timings`."""
    if settings.retrieval not in MODES:
        raise ValueError(f"Unknown retrieval mode {settings.retrieval!r}; expected one of {MODES}")
    hybrid = settings.retrieval == "hybrid"
    # How many chunks retrieval hands on: the reranker needs a wide pool, otherwise just top_k
    keep = max(config.RERANK_CANDIDATES, settings.top_k) if settings.reranker else settings.top_k
    # Hybrid: each retriever returns a wider candidate pool before fusion
    n = max(config.HYBRID_CANDIDATES, keep) if hybrid else keep
    lists = {}

    if settings.retrieval in ("dense", "hybrid"):
        t = time.perf_counter()
        query_vec = embed_query(question)
        timings["embed_s"] = time.perf_counter() - t
        t = time.perf_counter()
        lists["dense"] = dense_search(query_vec, n)
        timings["dense_s"] = time.perf_counter() - t

    if settings.retrieval in ("lexical", "hybrid"):
        t = time.perf_counter()
        lists["lexical"] = lexical_search(question, n, settings.lexical_backend)
        timings["lexical_s"] = time.perf_counter() - t

    if hybrid:
        t = time.perf_counter()
        candidates = rrf_fuse(lists, keep)
        timings["fusion_s"] = time.perf_counter() - t
    else:
        candidates = next(iter(lists.values()))

    if not settings.reranker:
        return candidates
    t = time.perf_counter()
    reranked = rerank(question, candidates, settings.top_k, settings.reranker)
    timings["rerank_s"] = time.perf_counter() - t
    if settings.dynamic_k and reranked:
        # Keep chunks close to the best score; a big gap means the rest are noise for the LLM
        best = reranked[0].score
        reranked = [c for c in reranked if c.score >= best - settings.dynamic_k_margin]
    return reranked


def warm_up(settings: RagSettings | None = None) -> dict:
    """Do on startup what the first query would otherwise pay for: connect the vector store, load the
    embedding model, the reranker and the BM25 index, and build the LLM client. Returns seconds per step."""
    settings = settings or RagSettings()
    steps = {
        "vector_store": get_store().ready,
        "embedding_model": lambda: embed_query("warm up"),
        "llm_client": llm.client,  # fails fast on a missing API key; no tokens spent
    }
    if settings.reranker:
        steps["reranker"] = lambda: warm_up_reranker(settings.reranker)
    if settings.retrieval != "dense" and settings.lexical_backend == "bm25":
        steps["bm25_index"] = bm25_index
    timings = {}
    for name, step in steps.items():
        t = time.perf_counter()
        step()
        timings[name] = round(time.perf_counter() - t, 3)
    log.info("warm-up | %s", timings)
    return timings


def assemble_context(question: str, chunks: list[RetrievedChunk], settings: RagSettings,
                     timings: dict) -> list[RetrievedChunk]:
    """Turn the selected chunks into the passages the LLM reads (each step optional)."""
    t = time.perf_counter()
    if settings.expand_parents:
        chunks = expand_to_parents(chunks)  # no-op unless the index is parent_child
    if settings.dedup:
        chunks = dedup(chunks)
    if settings.merge_adjacent:
        chunks = merge_adjacent(chunks)
    if settings.compress:
        chunks = compress(question, chunks, settings.compress_margin)
    timings["context_s"] = time.perf_counter() - t
    return chunks


def answer_sql(question: str, settings: RagSettings, timings: dict) -> RagResult:
    """Text-to-SQL route: question -> SELECT -> rows -> short natural-language answer."""
    from rag.tabular import SQL_ANSWER_PROMPT, answer_with_sql

    t = time.perf_counter()
    out = answer_with_sql(question, settings.model)
    timings["sql_s"] = time.perf_counter() - t
    result = RagResult(question, None, [], settings, route="sql",
                       sql={"query": out["sql"], "rows": out["rows"]})
    result.messages = [{"role": "user", "content": SQL_ANSWER_PROMPT.format(
        question=question, sql=out["sql"], rows=json.dumps(out["rows"], default=str)[:4000])}]
    t = time.perf_counter()
    result.answer, usage = llm.chat(result.messages, settings.model, settings.temperature, settings.max_tokens)
    timings["generation_s"] = time.perf_counter() - t
    # Tokens for both calls: generating the SQL and phrasing the answer
    result.usage = {k: out["usage"].get(k, 0) + usage.get(k, 0) for k in ("prompt_tokens", "completion_tokens")}
    return result


def answer(question: str, settings: RagSettings | None = None, generate_answer: bool = True,
           log_trace: bool = True) -> RagResult:
    """generate_answer=False runs retrieval only (no LLM call) — useful for debugging retrieval.
    log_trace=False keeps eval runs out of the query log."""
    settings = settings or RagSettings()
    timings = {}

    if generate_answer and settings.sql_routing:
        from rag.tabular import should_use_sql

        t = time.perf_counter()
        use_sql = should_use_sql(question, settings.model)
        timings["routing_s"] = time.perf_counter() - t
        if use_sql:
            error = None
            try:
                result = answer_sql(question, settings, timings)
            except Exception as e:  # bad SQL, timeout, no tables — fall back to normal retrieval
                log.warning("SQL route failed (%s: %s) — falling back to retrieval", type(e).__name__, e)
            else:
                timings["total_s"] = sum(timings.values())
                result.timings_s = {k: round(v, 4) for k, v in timings.items()}
                if log_trace:
                    _log(result, True, error)
                return result

    chunks = assemble_context(question, retrieve(question, settings, timings), settings, timings)
    result = RagResult(question, None, chunks, settings)
    error = None
    try:
        if generate_answer:
            result.messages = build_messages(question, chunks, settings.prompt_style, settings.system_prompt)
            t = time.perf_counter()
            result.answer, result.usage = llm.chat(result.messages, settings.model, settings.temperature,
                                                   settings.max_tokens)
            timings["generation_s"] = time.perf_counter() - t
            result.citations = parse_citations(result.answer, chunks)
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
        log.exception("Generation failed for question=%r", question)
        raise
    finally:
        timings["total_s"] = sum(timings.values())
        result.timings_s = {k: round(v, 4) for k, v in timings.items()}
        if log_trace:
            _log(result, generate_answer, error)
    return result


def _log(result: RagResult, generated: bool, error: str | None) -> None:
    s = result.settings
    log.info(
        "query | mode=%s | route=%s | retrieval=%s | prompt=%s | model=%s | top_k=%d | total=%s | tokens=%s | q=%r",
        "rag" if generated else "retrieval_only", result.route, _retrieval_label(s), s.prompt_style, s.model, s.top_k,
        fmt_seconds(result.timings_s["total_s"]), result.usage or "-", result.question,
    )
    log_query({
        "mode": "rag" if generated else "retrieval_only",
        "question": result.question,
        "answer": result.answer,
        "error": error,
        "settings": asdict(s),
        "retrieved": [{"chunk_id": c.chunk_id, "score": round(c.score, 4), "ranks": c.ranks} for c in result.chunks],
        "timings_s": result.timings_s,
        "usage": result.usage,
        "citations": result.citations,
        "route": result.route,
        "sql": result.sql.get("query"),
    })


def _retrieval_label(s: RagSettings) -> str:
    label = s.retrieval if s.retrieval == "dense" else f"{s.retrieval}:{s.lexical_backend}"
    if s.reranker:
        label += f"+rerank:{s.reranker.split('/')[-1]}"
        if s.dynamic_k:
            label += f"+dynk:{s.dynamic_k_margin}"
    return label
