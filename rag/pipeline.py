"""RAG pipeline: retrieve (dense / lexical / hybrid) -> rerank -> assemble context -> prompt -> LLM."""
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field

from rag import cache, config, facts, llm, memory
from rag.context import compress, dedup, expand_to_parents, merge_adjacent
from rag.embedder import depends_on_history, embed_query, is_smalltalk
from rag.logger import fmt_seconds, get_logger, log_query
from rag.prompts import SMALLTALK_REPLY, build_messages, is_abstention, parse_citations, verify_answer
from rag.reranker import rerank
from rag.reranker import warm_up as warm_up_reranker
from rag.retrieval import MODES, RetrievedChunk, bm25_index, dense_search, lexical_search, rrf_fuse
from rag.settings import RagSettings
from rag.store import get_store, index_meta

log = get_logger("pipeline")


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
    # {"verified": bool, "unsupported": [...]} — empty when verification is off or not applicable
    verification: dict = field(default_factory=dict)
    # Set when a *similar* question's answer was reused: {"question": ..., "similarity": ...}
    semantic_match: dict = field(default_factory=dict)
    route: str = "retrieval"                        # "retrieval", "sql" or "smalltalk"
    sql: dict = field(default_factory=dict)         # text-to-SQL route: {"query": ..., "rows": [...]}
    # Conversational memory. `session_id` is echoed back so a client can continue the conversation;
    # `rewritten` is the standalone question retrieval ran, set only when it differed from what the
    # user typed, so a bad rewrite is visible rather than silently replacing their words.
    session_id: str | None = None
    rewritten: str | None = None
    memory: dict = field(default_factory=dict)      # {"turns_used": n, "resumed": bool}
    # The HTTP request this ran for, so the query trace and the request log can be joined. The
    # error contract hands a user this id and promises the log explains it — but the HTTP line
    # has the status and the traceback while the trace has the timings, the chunks and the
    # tokens. Without it in both, "quote this id" only reaches half the story.
    request_id: str | None = None


def _run_retrievers(jobs: dict, timings: dict, parallel: bool) -> dict[str, list[RetrievedChunk]]:
    """Run the retrievers and record each one's seconds.

    Threads, not asyncio: both retrievers spend their time in a database driver or in numpy, which
    release the GIL, and threads keep the rest of the pipeline synchronous.

    Worth little against a local Postgres — dense and lexical are ~1.4 ms and ~0.4 ms, so the whole
    saving is under a millisecond. It matters when a retriever is remote (a hosted vector store is
    tens of milliseconds of network), which is why it is a setting rather than always-on.
    """
    def timed(name: str, job) -> tuple[str, list[RetrievedChunk]]:
        t = time.perf_counter()
        results = job()
        timings[f"{name}_s"] = time.perf_counter() - t
        return name, results

    if not parallel or len(jobs) < 2:
        return dict(timed(name, job) for name, job in jobs.items())
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        return dict(pool.map(lambda item: timed(*item), jobs.items()))


def _agreed_prefix(lists: dict[str, list[RetrievedChunk]]) -> int:
    """How many leading chunks every retriever ranked identically.

    0 means they disagree from the start. A longer prefix means more of the ordering is already
    settled, so the reranker has correspondingly less to decide.
    """
    ranked = [[c.chunk_id for c in results] for results in lists.values() if results]
    if len(ranked) < 2:
        return 0
    agreed = 0
    for position in zip(*ranked, strict=False):
        if len(set(position)) != 1:
            break
        agreed += 1
    return agreed


def retrieve(question: str, settings: RagSettings, timings: dict) -> list[RetrievedChunk]:
    """Runs the retriever(s) chosen in settings; records per-stage seconds into `timings`."""
    if settings.retrieval not in MODES:
        raise ValueError(f"Unknown retrieval mode {settings.retrieval!r}; expected one of {MODES}")
    hybrid = settings.retrieval == "hybrid"
    # How many chunks retrieval hands on: the reranker needs a wide pool, otherwise just top_k
    keep = max(config.RERANK_CANDIDATES, settings.top_k) if settings.reranker else settings.top_k
    # Hybrid: each retriever returns a wider candidate pool before fusion
    n = max(config.HYBRID_CANDIDATES, keep) if hybrid else keep
    jobs = {}
    if settings.retrieval in ("dense", "hybrid"):
        t = time.perf_counter()
        query_vec = embed_query(question)   # needed before dense search, so never parallel
        timings["embed_s"] = time.perf_counter() - t
        jobs["dense"] = lambda: dense_search(query_vec, n)
    if settings.retrieval in ("lexical", "hybrid"):
        jobs["lexical"] = lambda: lexical_search(question, n, settings.lexical_backend)

    lists = _run_retrievers(jobs, timings, settings.parallel_retrieval)

    if hybrid:
        t = time.perf_counter()
        candidates = rrf_fuse(lists, keep)
        timings["fusion_s"] = time.perf_counter() - t
    else:
        candidates = next(iter(lists.values()))

    if not settings.reranker:
        return candidates
    agreed = _agreed_prefix(lists) if settings.selective_rerank else 0
    if agreed:
        # The retrievers independently produced the same leading order, so there is nothing left
        # for the reranker (~1.3 s on CPU, ~63% of a query) to reorder. Measured on the golden
        # sets: they agree on the first chunk for 77% of questions, and it held the evidence every
        # time. Send exactly the agreed prefix under dynamic-k — RRF scores sit too close together
        # for a margin cutoff (0.0328 vs 0.0323 on neighbours), and a multi-hop question needs the
        # second chunk as well as the first.
        timings["rerank_s"] = 0.0
        return candidates[:agreed if settings.dynamic_k else settings.top_k]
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
    # The nearest-set classifiers embed their anchor sets on first use — measured at ~1.5 s, which
    # the first real query would otherwise pay inside its routing step.
    if settings.smalltalk_routing:
        steps["smalltalk_anchors"] = lambda: is_smalltalk("warm up")
    if settings.memory and settings.rewrite_queries:
        steps["rewrite_anchors"] = lambda: depends_on_history("warm up")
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
    from rag.sheets import SQL_ANSWER_PROMPT, answer_with_sql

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
           log_trace: bool = True, session_id: str | None = None,
           user_id: str | None = None, request_id: str | None = None) -> RagResult:
    """generate_answer=False runs retrieval only (no LLM call) — useful for debugging retrieval.
    log_trace=False keeps eval runs out of the query log.

    `request_id` ties this run to its HTTP request in the logs; None outside one (CLI, evals),
    where there is nothing to correlate.
    session_id turns on conversational memory: earlier turns are loaded, a follow-up is resolved
    against them, and this turn is recorded.
    user_id loads durable facts about that user into the prompt as context. It is independent of
    session_id: a returning user is still personalised on the first turn of a new conversation."""
    settings = settings or RagSettings()
    timings = {}

    kind = "answer" if generate_answer else "retrieval"
    built_at = index_meta().get("built_at") if settings.use_cache else None

    # Small talk first, before memory is even loaded: a greeting needs no history, no rewrite and
    # no retrieval, so the cheapest route stays the cheapest. Measured before this existed at
    # ~4.2 s and ~1000 prompt tokens per turn, against ~28 ms for the retrieval it also skips.
    if settings.smalltalk_routing and is_smalltalk(question):
        # The grounded prompt would otherwise answer a greeting "I could not find this in the
        # available documents", because there is no evidence in the corpus for "hello".
        result = RagResult(question, SMALLTALK_REPLY, [], settings, route="smalltalk",
                           session_id=session_id, request_id=request_id)
        timings["total_s"] = sum(timings.values())
        result.timings_s = {k: round(v, 4) for k, v in timings.items()}
        smalltalk_key = cache.make_key(kind, question, settings, built_at) if settings.use_cache else None
        if smalltalk_key:
            _store_in_cache(smalltalk_key, kind, question, settings, built_at, result)
        if log_trace:
            _log(result, generate_answer, None)
        return result

    conversation, search_query = _load_memory(question, settings, session_id, timings, user_id)
    user_facts = _load_facts(settings, user_id, timings)
    # Keyed on the history as well: "and the Pro plan?" is the same string in every conversation
    # that asks it, with a different correct answer in each. The facts join the same digest rather
    # than getting a key component of their own — both are per-user prompt state, and a second
    # component would mean two places to remember when adding a third.
    digest = _state_digest(conversation, user_facts)
    cache_key = cache.make_key(kind, question, settings, built_at, digest) if settings.use_cache else None
    if cache_key:
        hit = cache.get(cache_key)
        if hit is None and settings.semantic_cache:
            hit = cache.find_similar(kind, question, settings, built_at, settings.semantic_threshold, digest)
        if hit:
            result = _result_from_cache(question, settings, hit)
            result.session_id = conversation.session_id if conversation else session_id
            result.request_id = request_id
            log.info("cache hit | %s | q=%r", "semantic" if hit.get("semantic_match") else "exact", question)
            if log_trace:
                _log(result, generate_answer, None)
            return result

    if generate_answer and settings.sql_routing:
        from rag.sheets import should_use_sql

        t = time.perf_counter()
        use_sql = should_use_sql(question, settings.model)
        timings["routing_s"] = time.perf_counter() - t
        if use_sql:
            error = None
            try:
                # The resolved question, so "and for the Pro plan?" becomes answerable SQL
                result = answer_sql(search_query, settings, timings)
            except Exception as e:  # bad SQL, timeout, no tables — fall back to normal retrieval
                log.warning("SQL route failed (%s: %s) — falling back to retrieval", type(e).__name__, e)
            else:
                result.question = question          # the user's words, not the rewrite
                result.request_id = request_id
                _attach_memory(result, conversation, search_query)
                timings["total_s"] = sum(timings.values())
                result.timings_s = {k: round(v, 4) for k, v in timings.items()}
                if cache_key:
                    _store_in_cache(cache_key, kind, question, settings, built_at, result, digest)
                _record_turn(conversation, result)
                if log_trace:
                    _log(result, True, error)
                return result

    # Retrieval and context use the resolved question; the prompt and the record keep the original.
    chunks = assemble_context(search_query, retrieve(search_query, settings, timings), settings, timings)
    result = RagResult(question, None, chunks, settings, request_id=request_id)
    _attach_memory(result, conversation, search_query)
    error = None
    try:
        if generate_answer:
            # The rewrite goes to the model too: it is the unambiguous form of the same question,
            # and the history is there anyway for anything the rewrite could not capture.
            result.messages = build_messages(search_query, chunks, settings.prompt_style,
                                             settings.system_prompt,
                                             memory.as_messages(conversation) if conversation else None,
                                             user_facts)
            t = time.perf_counter()
            result.answer, result.usage = llm.chat(result.messages, settings.model, settings.temperature,
                                                   settings.max_tokens)
            timings["generation_s"] = time.perf_counter() - t
            result.citations = parse_citations(result.answer, chunks)
            if settings.verify_answers and not is_abstention(result.answer):
                t = time.perf_counter()
                result.verification = verify_answer(result.answer, chunks)
                timings["verify_s"] = time.perf_counter() - t
                if not result.verification["verified"]:
                    log.warning("unsupported claims | q=%r | %s", question,
                                [u["sentence"][:80] for u in result.verification["unsupported"]])
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
        log.exception("Generation failed for question=%r", question)
        raise
    finally:
        timings["total_s"] = sum(timings.values())
        result.timings_s = {k: round(v, 4) for k, v in timings.items()}
        if cache_key and not error:
            _store_in_cache(cache_key, kind, question, settings, built_at, result, digest)
        if not error:
            _record_turn(conversation, result)
        if log_trace:
            _log(result, generate_answer, error)
    return result


def _load_memory(question: str, settings: RagSettings, session_id: str | None,
                 timings: dict, user_id: str | None = None) -> tuple[memory.Conversation | None, str]:
    """Load the conversation and resolve the question against it.

    Returns (conversation, search_query). `conversation` is None when memory is off or no session
    was given, and `search_query` is then the question unchanged — so a stateless caller follows
    exactly the path it did before memory existed.
    """
    if not settings.memory or not session_id:
        return None, question
    t = time.perf_counter()
    conversation = memory.load(session_id, user_id)
    timings["memory_load_s"] = time.perf_counter() - t

    if not settings.rewrite_queries:
        return conversation, question
    # Nothing to resolve a reference against. Checked before the gate because it is free and
    # decides the same thing: the first turn of every conversation takes this path.
    if conversation.empty and not conversation.previous_session_id:
        return conversation, question
    t = time.perf_counter()
    dependent = depends_on_history(question)
    timings["gate_s"] = time.perf_counter() - t
    if not dependent:
        # The common case, and the whole point of the gate: deciding this costs ~0 ms (the query
        # embedding it needs is one retrieval reuses from the LRU cache) and saves the rewrite's
        # ~166 ms, which keeps memory off the latency budget of a self-contained question.
        return conversation, question

    # A rolled-over session has no history of its own, but the question needs some: recover the
    # conversation it replaced rather than retrieving against a dangling reference.
    if conversation.empty and (previous := memory.resume_previous(conversation)):
        conversation = previous
    t = time.perf_counter()
    search_query = memory.rewrite_question(question, conversation, settings.model)
    timings["rewrite_s"] = time.perf_counter() - t
    if search_query != question:
        log.info("rewrote query | %r -> %r", question, search_query)
    return conversation, search_query


def _load_facts(settings: RagSettings, user_id: str | None, timings: dict) -> list[str]:
    """Durable facts about this user, for the prompt preamble. Empty list when there are none.

    Keyed on `user_id` alone, deliberately not on the session: a returning user should be
    personalised on the first turn of a new conversation, which is the only turn where there is no
    session history to personalise from.

    `facts.live` already degrades to `[]` when Postgres is down, so a missing preamble costs
    personalisation and never the answer.
    """
    if not settings.memory or not settings.user_facts or not user_id:
        return []
    t = time.perf_counter()
    found = [f.fact for f in facts.live(user_id)]
    timings["facts_load_s"] = time.perf_counter() - t
    return found


def _state_digest(conversation: memory.Conversation | None, user_facts: list[str]) -> str | None:
    """One fingerprint of everything per-user that reaches the prompt, for the cache key.

    Facts belong in here for the same reason history does, and the failure is worse: without them
    the *same* question from two users with different facts shares one cache entry, so whoever
    asked first decides the other's answer — a cross-user leak through the cache rather than
    through the prompt. None when there is neither, so a stateless query keeps sharing entries
    exactly as before.
    """
    history = memory.history_digest(conversation) if conversation else None
    if not user_facts:
        return history
    import hashlib

    payload = json.dumps([history, sorted(user_facts)])
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _attach_memory(result: RagResult, conversation: memory.Conversation | None, search_query: str) -> None:
    """Record on the result what memory contributed, so a client and the logs can see it."""
    if conversation is None:
        return
    result.session_id = conversation.session_id
    # Only when it differs: a rewrite that changed nothing is noise in the response and the log
    result.rewritten = search_query if search_query != result.question else None
    result.memory = {"turns_used": len(conversation.turns), "resumed": conversation.resumed}


def _record_turn(conversation: memory.Conversation | None, result: RagResult) -> None:
    """Append this exchange to the conversation. Never raises: the answer is already given."""
    if conversation is None:
        return
    memory.append(conversation, memory.Turn(
        # Overwritten by `append` with the index the database assigns — a value computed here
        # would be stale as soon as a second request shares this session.
        turn_index=conversation.turn_count,
        question=result.question,
        answer=result.answer,
        rewritten=result.rewritten,
        cited=result.citations.get("cited", []),
        route=result.route,
    ))


def _result_to_cache(result: RagResult) -> dict:
    """The parts of a result worth storing. `messages` is left out: it is large, reconstructable,
    and only useful for debugging the request that produced it."""
    return {
        "answer": result.answer,
        "chunks": [asdict(c) for c in result.chunks],
        "citations": result.citations,
        "verification": result.verification,
        "usage": result.usage,
        "route": result.route,
        "sql": result.sql,
        "timings_s": result.timings_s,
    }


def _store_in_cache(key: str, kind: str, question: str, settings: RagSettings,
                    built_at: str | None, result: RagResult, history_digest: str | None = None) -> None:
    cache.set(key, _result_to_cache(result))
    if settings.semantic_cache:
        # Same scope the key used, or the stored embedding would never be found again
        cache.remember_question(kind, question, settings, built_at, history_digest=history_digest)


def _result_from_cache(question: str, settings: RagSettings, data: dict) -> RagResult:
    result = RagResult(question, data["answer"], [RetrievedChunk(**c) for c in data["chunks"]], settings)
    result.citations, result.verification = data["citations"], data["verification"]
    result.usage, result.route, result.sql = data["usage"], data["route"], data["sql"]
    # Keep what the work originally cost, and record that this time it cost a cache lookup
    result.timings_s = {**data["timings_s"], "cached": True, "total_s": 0.0}
    result.semantic_match = data.get("semantic_match", {})
    return result


def _log(result: RagResult, generated: bool, error: str | None) -> None:
    s = result.settings
    log.info(
        "query | mode=%s | route=%s | retrieval=%s | prompt=%s | model=%s | top_k=%d | total=%s | tokens=%s | q=%r",
        "rag" if generated else "retrieval_only", result.route, _retrieval_label(s), s.prompt_style, s.model, s.top_k,
        fmt_seconds(result.timings_s["total_s"]), result.usage or "-", result.question,
    )
    log_query({
        "request_id": result.request_id,
        "mode": "rag" if generated else "retrieval_only",
        "question": result.question,
        "answer": result.answer,
        "error": error,
        "settings": asdict(s),
        "retrieved": [{"chunk_id": c.chunk_id, "score": round(c.score, 4), "ranks": c.ranks} for c in result.chunks],
        "timings_s": result.timings_s,
        "usage": result.usage,
        "citations": result.citations,
        "verification": result.verification,
        "route": result.route,
        "sql": result.sql.get("query"),
        "session_id": result.session_id,
        "rewritten": result.rewritten,
        "memory": result.memory or None,
    })


def _retrieval_label(s: RagSettings) -> str:
    label = s.retrieval if s.retrieval == "dense" else f"{s.retrieval}:{s.lexical_backend}"
    if s.reranker:
        label += f"+rerank:{s.reranker.split('/')[-1]}"
        if s.dynamic_k:
            label += f"+dynk:{s.dynamic_k_margin}"
    return label
