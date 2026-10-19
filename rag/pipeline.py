"""RAG pipeline: retrieve (dense / lexical / hybrid) -> rerank -> prompt (naive / grounded) -> Groq LLM."""
import time
from dataclasses import asdict, dataclass, field
from functools import lru_cache

from groq import Groq

from rag import config
from rag.context import compress, dedup, expand_to_parents, merge_adjacent
from rag.embedder import embed_query
from rag.logger import fmt_seconds, get_logger, log_query
from rag.prompts import build_messages, parse_citations
from rag.reranker import rerank
from rag.retrieval import MODES, RetrievedChunk, dense_search, lexical_search, rrf_fuse

log = get_logger("pipeline")


@dataclass
class RagSettings:
    """Runtime knobs. Defaults come from config; the UI dev tools override them per query."""
    top_k: int = config.TOP_K
    retrieval: str = config.RETRIEVAL_MODE          # dense | lexical | hybrid
    lexical_backend: str = config.LEXICAL_BACKEND   # bm25 | pg_fts
    reranker: str | None = config.RERANKER          # cross-encoder model name, or None = off
    dynamic_k: bool = config.DYNAMIC_K              # with a reranker: send fewer chunks when one clearly wins
    dynamic_k_margin: float = config.DYNAMIC_K_MARGIN
    expand_parents: bool = config.EXPAND_PARENTS    # context assembly (see rag/context.py)
    dedup: bool = config.DEDUP
    merge_adjacent: bool = config.MERGE_ADJACENT
    compress: bool = config.COMPRESS
    compress_margin: float = config.COMPRESS_MARGIN
    model: str = config.GROQ_MODEL
    temperature: float = 0.0
    max_tokens: int = 1024
    prompt_style: str = config.PROMPT_STYLE         # naive | grounded
    system_prompt: str | None = None                # None = the prompt style's default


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


_max_retries = 2


def set_max_retries(n: int) -> None:
    """SDK retries on 429 sleep *inside* the timed generation call. Evals set 0 and wait outside instead."""
    global _max_retries
    _max_retries = n
    _groq.cache_clear()


@lru_cache(maxsize=1)
def _groq() -> Groq:
    if not config.GROQ_API_KEY:
        raise SystemExit("GROQ_API_KEY missing — copy .env.example to .env and add your key")
    return Groq(api_key=config.GROQ_API_KEY, max_retries=_max_retries)


def list_models() -> list[str]:
    """Chat models available on this Groq key (speech + guard models filtered out)."""
    skip = ("whisper", "tts", "playai", "orpheus", "guard")
    return sorted(m.id for m in _groq().models.list().data if not any(s in m.id for s in skip))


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


def generate(messages: list[dict], settings: RagSettings) -> tuple[str, dict]:
    resp = _groq().chat.completions.create(
        model=settings.model,
        temperature=settings.temperature,
        max_tokens=settings.max_tokens,
        messages=messages,
    )
    usage = {"prompt_tokens": resp.usage.prompt_tokens, "completion_tokens": resp.usage.completion_tokens}
    return resp.choices[0].message.content, usage


def answer(question: str, settings: RagSettings | None = None, generate_answer: bool = True,
           log_trace: bool = True) -> RagResult:
    """generate_answer=False runs retrieval only (no LLM call) — useful for debugging retrieval.
    log_trace=False keeps eval runs out of the query log."""
    settings = settings or RagSettings()
    timings = {}

    chunks = assemble_context(question, retrieve(question, settings, timings), settings, timings)
    result = RagResult(question, None, chunks, settings)
    error = None
    try:
        if generate_answer:
            result.messages = build_messages(question, chunks, settings.prompt_style, settings.system_prompt)
            t = time.perf_counter()
            result.answer, result.usage = generate(result.messages, settings)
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
        "query | mode=%s | retrieval=%s | prompt=%s | model=%s | top_k=%d | total=%s | tokens=%s | q=%r",
        "rag" if generated else "retrieval_only", _retrieval_label(s), s.prompt_style, s.model, s.top_k,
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
    })


def _retrieval_label(s: RagSettings) -> str:
    label = s.retrieval if s.retrieval == "dense" else f"{s.retrieval}:{s.lexical_backend}"
    if s.reranker:
        label += f"+rerank:{s.reranker.split('/')[-1]}"
        if s.dynamic_k:
            label += f"+dynk:{s.dynamic_k_margin}"
    return label
