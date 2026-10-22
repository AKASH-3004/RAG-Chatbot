"""Shared query cache: answers and retrieved chunks, keyed by question *and* settings.

Why Redis rather than `functools.lru_cache`: an LRU lives in one process, so four uvicorn workers
keep four separate caches and a repeated question usually misses. A shared cache is the point —
the speed difference on a single machine is secondary (a Redis round trip is ~1 ms, roughly what
re-embedding a query costs).

Only *query-time* results belong here. Models (`llm`, `reranker`, `embedder`) and the BM25 index
stay in-process: they are unserialisable or per-worker by nature, and caching them elsewhere would
be slower, not faster.

Exact-match only, deliberately. Semantic caching (reusing a similar question's answer) can cut API
calls a lot, but a mis-tuned similarity threshold serves users a confidently wrong answer — and
questions like "var vs let scope" and "var vs let hoisting" embed almost identically while needing
different answers. That needs its own eval before it goes anywhere near a default.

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


def make_key(kind: str, question: str, settings, index_built_at: str | None = None) -> str:
    """Cache key for one query.

    Includes the settings and the index build time, because the same question asked with a
    different `top_k`, reranker or prompt — or after a re-ingest — is a different question.
    """
    payload = json.dumps({
        "question": question.strip(),
        "settings": asdict(settings) if hasattr(settings, "__dataclass_fields__") else settings,
        "index": index_built_at,
    }, sort_keys=True, default=str)
    digest = hashlib.sha256(payload.encode()).hexdigest()[:32]
    return f"rag:{SCHEMA_VERSION}:{kind}:{digest}"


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
