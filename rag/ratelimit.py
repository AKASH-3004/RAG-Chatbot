"""Admission control: how many requests one caller may make per window.

This is *our* limit on *our* callers. It is the opposite end of the pipe from the provider's
limit on us (`rag.llm.describe_failure`), and the two exist for different reasons: the provider
limit protects the provider, this one stops a single caller from spending everyone's shared
token budget. Both surface as 429 with `retry-after`, because a client backs off the same way
either way.

**Identity, with no authentication.** There is no auth layer yet, so a caller is identified by
what the transport can show us:

    IP + device id   ->  one bucket

The IP alone is wrong behind NAT: a whole office shares one address, so one colleague's loop
would rate-limit everybody. A device id (`X-Device-Id`) splits that bucket back apart. But a
client-supplied header is trivially forged, so the rule is one-directional:

    a device id may only ever make a bucket SMALLER, never larger

Forging one moves you to a different, equally-sized bucket; it does not raise your limit. An
attacker with a fresh id per request still cannot exceed the IP's own ceiling, because the IP is
limited too — every request is counted against *both* buckets and the stricter one wins. That is
the whole reason the IP bucket survives alongside the device bucket.

**Fixed window, not a token bucket.** A fixed window lets a caller spend the whole allowance in
one burst at a boundary — in the worst case 2x the limit across two adjacent windows. That is
acceptable here and a sliding window is not worth the extra Redis keys: the limit exists to stop
a runaway client, not to shape traffic smoothly.

**Redis down means allow.** A limiter is an optional dependency, exactly like the cache: it logs
once and lets the request through. The alternative — failing closed — turns a Redis blip into a
total outage, which is a worse failure than a brief window with no limit.
"""
import time
from dataclasses import dataclass

from rag import config
from rag.logger import get_logger

log = get_logger("ratelimit")

DEVICE_HEADER = "X-Device-Id"

# A forged device id must not become a cache-busting key of unbounded length, and it is only ever
# an opaque bucket label, so anything longer is truncated rather than rejected.
_DEVICE_ID_MAX = 64


@dataclass(frozen=True)
class Decision:
    """The answer for one request, and everything a client needs to back off correctly."""
    allowed: bool
    limit: int
    remaining: int
    reset_s: int          # seconds until the window rolls over
    retry_after_s: int    # 0 when allowed

    def headers(self) -> dict[str, str]:
        """The conventional RateLimit-* headers, so a client can self-regulate before being told no."""
        h = {
            "RateLimit-Limit": str(self.limit),
            "RateLimit-Remaining": str(self.remaining),
            "RateLimit-Reset": str(self.reset_s),
        }
        if not self.allowed:
            h["retry-after"] = str(self.retry_after_s)
        return h


class RateLimited(Exception):
    """Raised when a caller is over their limit. Carries the decision so the handler can shape a 429."""

    def __init__(self, decision: Decision):
        self.decision = decision
        super().__init__(f"Rate limit of {decision.limit} requests/minute exceeded; "
                         f"retry in {decision.retry_after_s}s.")


def device_id(raw: str | None) -> str | None:
    """Normalise a client-supplied device id, or None if it cannot be used as a bucket label.

    Normalised the same way everywhere so one device does not land in two buckets by case or
    whitespace alone — the same reason cache keys are normalised before hashing.
    """
    if not raw:
        return None
    cleaned = raw.strip()[:_DEVICE_ID_MAX]
    # Only an opaque label is wanted: anything that could be read as structure (a path, a Redis
    # key separator, a newline) is rejected rather than escaped.
    if not cleaned or not all(c.isalnum() or c in "-_" for c in cleaned):
        return None
    return cleaned.lower()


def check(ip: str | None, raw_device_id: str | None = None, *, cost: int = 1) -> Decision:
    """Count one request against this caller and say whether it may proceed.

    Every request is counted against the IP bucket *and*, when a device id is present, that
    device's bucket. The stricter of the two decides, which is what stops a forged id from
    buying more than the IP's own allowance.
    """
    if not config.RATE_LIMIT_ENABLED:
        return _unlimited()

    client = _redis()
    if client is None:
        return _unlimited()

    device = device_id(raw_device_id)
    buckets = [("ip", ip or "unknown", config.RATE_LIMIT_PER_MINUTE)]
    if device:
        buckets.append((f"dev:{ip or 'unknown'}", device, config.RATE_LIMIT_DEVICE_PER_MINUTE))

    try:
        decisions = [_count(client, kind, value, limit, cost) for kind, value, limit in buckets]
    except Exception as e:
        # Same contract as the cache: an unreachable limiter degrades, it does not fail requests.
        log.warning("ratelimit | unavailable (%s: %s) — allowing request", type(e).__name__, e)
        return _unlimited()

    # The strictest bucket wins: a rejection anywhere rejects, otherwise report the tightest
    # remaining count so the client sees the limit it will actually hit first.
    denied = [d for d in decisions if not d.allowed]
    if denied:
        return max(denied, key=lambda d: d.retry_after_s)
    return min(decisions, key=lambda d: d.remaining)


def reset(ip: str | None, raw_device_id: str | None = None) -> None:
    """Forget a caller's counters. For tests and for clearing a limit by hand."""
    client = _redis()
    if client is None:
        return
    keys = [_key("ip", ip or "unknown", _window_start())]
    if device := device_id(raw_device_id):
        keys.append(_key(f"dev:{ip or 'unknown'}", device, _window_start()))
    try:
        client.delete(*keys)
    except Exception as e:
        log.warning("ratelimit | reset failed (%s: %s)", type(e).__name__, e)


def _count(client, kind: str, value: str, limit: int, cost: int) -> Decision:
    """Increment one bucket and judge it.

    INCR and EXPIRE in a single pipeline: two round trips would let a process die between them
    and leave a key with no TTL, which would ban that caller until Redis was flushed by hand.
    """
    window_start = _window_start()
    key = _key(kind, value, window_start)
    pipe = client.pipeline()
    pipe.incrby(key, cost)
    pipe.expire(key, config.RATE_LIMIT_WINDOW_S)
    used, _ = pipe.execute()

    reset_s = max(1, int(window_start + config.RATE_LIMIT_WINDOW_S - time.time()))
    allowed = used <= limit
    return Decision(
        allowed=allowed,
        limit=limit,
        remaining=max(0, limit - used),
        reset_s=reset_s,
        retry_after_s=0 if allowed else reset_s,
    )


def _window_start() -> int:
    return int(time.time()) // config.RATE_LIMIT_WINDOW_S * config.RATE_LIMIT_WINDOW_S


def _key(kind: str, value: str, window_start: int) -> str:
    # The window start is in the key, so an expired window's counter simply stops being found —
    # there is nothing to reset on a schedule.
    return f"ratelimit:{kind}:{value}:{window_start}"


def _unlimited() -> Decision:
    limit = config.RATE_LIMIT_PER_MINUTE
    return Decision(allowed=True, limit=limit, remaining=limit,
                    reset_s=config.RATE_LIMIT_WINDOW_S, retry_after_s=0)


def _redis():
    """The shared Redis connection, reused from the cache so there is one pool, not two.

    The cache returns None when CACHE_ENABLED is off — but that switch is about *caching*, not
    about admission control, so the limiter opens its own connection in that case rather than
    silently disabling itself.
    """
    from rag import cache

    if client := cache._client():
        return client
    return _own_client()


_own: object | None = None
_own_tried = False


def _own_client():
    """A connection of our own, for when caching is disabled but limiting is not."""
    global _own, _own_tried
    if _own_tried:
        return _own
    _own_tried = True
    try:
        import redis

        client = redis.Redis.from_url(config.REDIS_URL, decode_responses=True,
                                      socket_connect_timeout=config.CACHE_TIMEOUT_S,
                                      socket_timeout=config.CACHE_TIMEOUT_S)
        client.ping()
        log.info("ratelimit | connected | %s", config.REDIS_URL)
        _own = client
    except Exception as e:
        log.warning("ratelimit | no Redis (%s: %s) — not limiting", type(e).__name__, e)
        _own = None
    return _own


def _reset_connection() -> None:
    """Drop the cached connection so a test can point the limiter at a different Redis."""
    global _own, _own_tried
    _own, _own_tried = None, False
