"""Shared query cache: answers and retrieved chunks, keyed by question *and* settings.

Why Redis rather than `functools.lru_cache`: an LRU lives in one process, so four uvicorn workers
keep four separate caches and a repeated question usually misses. A shared cache is the point —
the speed difference on a single machine is secondary (a Redis round trip is ~1 ms, roughly what
re-embedding a query costs).

Only *query-time* results belong here. Models (`llm`, `reranker`, `embedder`) and the BM25 index
stay in-process: they are unserialisable or per-worker by nature, and caching them elsewhere would
be slower, not faster.

Two layers: an exact-match lookup, then an optional **semantic** one that reuses the answer to a
sufficiently similar question. Semantic caching is where a cache can start lying — reuse the answer
to a question that only *looks* the same and the user gets a confident, wrong answer — so the
threshold is measured, not guessed (see SEMANTIC_THRESHOLD in rag/config.py), and it is checked
against the same embeddings retrieval uses.

Redis being unreachable is never fatal: every operation degrades to a miss, so the pipeline runs
exactly as it did before caching existed.
"""
import hashlib
import json
from dataclasses import asdict
from functools import lru_cache

from rag import config
from rag.logger import get_logger

log = get_logger("cache")

# Bumped when a change makes older entries wrong (a new prompt, a different chunk format…).
# Entries from a previous version simply never match, so there is nothing to purge by hand.
SCHEMA_VERSION = "v1"


@lru_cache(maxsize=1)
def _client():
    """The Redis connection, or None when caching is off or Redis cannot be reached."""
    if not config.CACHE_ENABLED:
        return None
    try:
        import redis

        client = redis.Redis.from_url(config.REDIS_URL, decode_responses=True,
                                      socket_connect_timeout=config.CACHE_TIMEOUT_S,
                                      socket_timeout=config.CACHE_TIMEOUT_S)
        client.ping()
        log.info("cache | connected | %s", config.REDIS_URL)
        return client
    except Exception as e:
        # A cache is an optimisation: say so once and carry on uncached.
        log.warning("cache | unavailable (%s: %s) — running without it", type(e).__name__, e)
        return None


def available() -> bool:
    return _client() is not None


def make_key(kind: str, question: str, settings, index_built_at: str | None = None,
             history_digest: str | None = None) -> str:
    """Cache key for one query.

    Includes the settings and the index build time, because the same question asked with a
    different `top_k`, reranker or prompt — or after a re-ingest — is a different question.

    `history_digest` is what keeps conversational queries apart. "And the Pro plan?" is the same
    string in every conversation that asks it, with a different correct answer in each; without the
    digest the first one cached would answer them all. None for a stateless query, so those keep
    sharing entries exactly as before.
    """
    payload = json.dumps({
        "question": _normalise(question),
        "settings": asdict(settings) if hasattr(settings, "__dataclass_fields__") else settings,
        "index": index_built_at,
        **({"history": history_digest} if history_digest else {}),
    }, sort_keys=True, default=str)
    digest = hashlib.sha256(payload.encode()).hexdigest()[:32]
    return f"rag:{SCHEMA_VERSION}:{kind}:{digest}"


def _normalise(question: str) -> str:
    """One question, one key.

    `.strip()` alone left "what is X?" and "What  is  X?" as separate entries for the same
    question — three cache entries where there should be one, each paying for its own LLM call.
    Case and internal spacing are not significant to retrieval (the embedder lower-cases, and
    BM25 tokenises on whitespace), so folding both here loses nothing and triples the hit rate
    on the variants a human actually types.

    Deliberately *not* stripping punctuation: "Can I?" and "Can I" are the same question, but
    removing a `?` would also merge "100" with "100%" in a question about a rate.
    """
    return " ".join(question.split()).casefold()


def _vector_key(kind: str, settings, index_built_at: str | None, history_digest: str | None = None) -> str:
    """Redis key holding the stored questions for one (kind, settings, index, history) combination.

    Separate lists per combination: a cached answer is only reusable for a question asked the same
    way, so comparing against questions asked differently would be meaningless.

    History is part of the scope for the same reason it is part of `make_key`, only more sharply:
    follow-ups are *short*, so two unrelated ones ("and the Pro plan?" / "and the Pro tier?") score
    far higher against each other than two full questions would. Comparing them across
    conversations is exactly the confident-wrong-answer case this module warns about.
    """
    scope = json.dumps({"settings": asdict(settings) if hasattr(settings, "__dataclass_fields__") else settings,
                        "index": index_built_at,
                        **({"history": history_digest} if history_digest else {})},
                       sort_keys=True, default=str)
    return f"rag:{SCHEMA_VERSION}:{kind}:index:{hashlib.sha256(scope.encode()).hexdigest()[:32]}"


def find_similar(kind: str, question: str, settings, index_built_at: str | None,
                 threshold: float = config.SEMANTIC_THRESHOLD, history_digest: str | None = None) -> dict | None:
    """The cached answer to a question close enough to this one, or None.

    Compares against the questions stored for the same settings, index and conversation history,
    using the retrieval embedding model, and only accepts a match above `threshold`.
    """
    client = _client()
    if client is None:
        return None
    from rag.embedder import embed_query  # imported here: cache must not pull in torch at startup

    try:
        stored = client.hgetall(_vector_key(kind, settings, index_built_at, history_digest))
    except Exception as e:
        log.warning("cache | semantic lookup failed (%s) — treating as a miss", type(e).__name__)
        return None
    if not stored:
        return None

    import numpy as np

    query_vec = embed_query(question)
    best_question, best_score = None, 0.0
    for other, vector_json in stored.items():
        score = float(query_vec @ np.array(json.loads(vector_json), dtype=np.float32))
        if score > best_score:
            best_question, best_score = other, score
    if best_score < threshold:
        return None
    # The same history digest the entry was stored under, or this lookup would always miss
    hit = get(make_key(kind, best_question, settings, index_built_at, history_digest))
    if hit is not None:
        log.info("cache | semantic hit %.3f | %r ~ %r", best_score, question, best_question)
        hit["semantic_match"] = {"question": best_question, "similarity": round(best_score, 4)}
    return hit


def remember_question(kind: str, question: str, settings, index_built_at: str | None,
                      ttl_s: int = config.CACHE_TTL_S, history_digest: str | None = None) -> None:
    """Store a question's embedding so later, similar questions can find its answer."""
    client = _client()
    if client is None:
        return
    from rag.embedder import embed_query

    key = _vector_key(kind, settings, index_built_at, history_digest)
    try:
        client.hset(key, question.strip(), json.dumps(embed_query(question).tolist()))
        client.expire(key, ttl_s)
        # Keep the comparison list bounded: every lookup scans it
        if client.hlen(key) > config.SEMANTIC_MAX_QUESTIONS:
            oldest = next(iter(client.hkeys(key)), None)
            if oldest:
                client.hdel(key, oldest)
    except Exception as e:
        log.warning("cache | could not store question embedding (%s)", type(e).__name__)


def get(key: str) -> dict | None:
    client = _client()
    if client is None:
        return None
    try:
        raw = client.get(key)
    except Exception as e:
        log.warning("cache | read failed (%s) — treating as a miss", type(e).__name__)
        return None
    if raw is None:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # Corrupt or written by an incompatible version: drop it and recompute
        client.delete(key)
        return None


def set(key: str, value: dict, ttl_s: int = config.CACHE_TTL_S) -> None:
    client = _client()
    if client is None:
        return
    try:
        client.setex(key, ttl_s, json.dumps(value, default=str))
    except Exception as e:
        log.warning("cache | write failed (%s) — continuing", type(e).__name__)


def clear() -> int:
    """Drop every entry this app owns. Returns how many keys were removed."""
    client = _client()
    if client is None:
        return 0
    removed = 0
    for key in client.scan_iter(match="rag:*", count=500):
        removed += client.delete(key)
    log.info("cache | cleared %d keys", removed)
    return removed


def stats() -> dict:
    """Hit rate and size, for /health and the UI."""
    client = _client()
    if client is None:
        return {"available": False}
    try:
        info = client.info("stats")
        hits, misses = info.get("keyspace_hits", 0), info.get("keyspace_misses", 0)
        lookups = hits + misses
        return {
            "available": True,
            "entries": sum(1 for _ in client.scan_iter(match="rag:*", count=500)),
            # Server-wide counters: they cover every client of this Redis, not only this app
            "server_hits": hits,
            "server_hit_rate": round(hits / lookups, 3) if lookups else None,
        }
    except Exception as e:
        return {"available": False, "error": f"{type(e).__name__}: {e}"}
