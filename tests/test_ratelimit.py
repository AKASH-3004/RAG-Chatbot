"""Rate limiting and provider-failure messages.

Two features that both answer the same question — "what does a caller see when they cannot have
what they asked for?" — tested together because they both end as a 429 with `retry-after` and a
client must be able to tell them apart.

The limiter is tested against a fake Redis rather than a real one: the behaviour under test is
the counting and the decision, not Redis itself, and a test that needs a running server is a test
that gets skipped.
"""
import time
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    RateLimitError,
)

from rag import config, ratelimit
from rag.llm import describe_failure

# This module is the one that *wants* the limiter running; conftest.py turns it off everywhere
# else so a shared Redis counter cannot make unrelated tests fail by ordering.
pytestmark = pytest.mark.rate_limited


class FakeRedis:
    """Enough Redis for the limiter: INCRBY, EXPIRE and DELETE behind a pipeline."""

    def __init__(self):
        self.store: dict[str, int] = {}
        self.expires: dict[str, int] = {}

    def pipeline(self):
        return FakePipeline(self)

    def delete(self, *keys):
        for k in keys:
            self.store.pop(k, None)


class FakePipeline:
    def __init__(self, redis):
        self.redis, self.ops = redis, []

    def incrby(self, key, amount):
        self.ops.append(("incrby", key, amount))

    def expire(self, key, seconds):
        self.ops.append(("expire", key, seconds))

    def execute(self):
        results = []
        for op, key, value in self.ops:
            if op == "incrby":
                self.redis.store[key] = self.redis.store.get(key, 0) + value
                results.append(self.redis.store[key])
            else:
                self.redis.expires[key] = value
                results.append(True)
        self.ops = []
        return results


@pytest.fixture
def fake_redis():
    redis = FakeRedis()
    with patch.object(ratelimit, "_redis", return_value=redis):
        yield redis


def _response(status: int, headers: dict | None = None) -> httpx.Response:
    return httpx.Response(status, headers=headers or {},
                          request=httpx.Request("POST", "https://provider.test/v1/chat"))


def _rate_limit_error(message: str, retry_after: str | None = None) -> RateLimitError:
    headers = {"retry-after": retry_after} if retry_after else {}
    return RateLimitError(message, response=_response(429, headers), body=None)


# ---------------------------------------------------------------- the limiter


class TestLimitCounting:
    def test_allows_up_to_the_limit_then_refuses(self, fake_redis):
        with patch.object(config, "RATE_LIMIT_PER_MINUTE", 3), \
             patch.object(config, "RATE_LIMIT_ENABLED", True):
            verdicts = [ratelimit.check("1.2.3.4").allowed for _ in range(4)]
        assert verdicts == [True, True, True, False]

    def test_remaining_counts_down(self, fake_redis):
        with patch.object(config, "RATE_LIMIT_PER_MINUTE", 3), \
             patch.object(config, "RATE_LIMIT_ENABLED", True):
            assert [ratelimit.check("1.2.3.4").remaining for _ in range(3)] == [2, 1, 0]

    def test_different_ips_have_separate_budgets(self, fake_redis):
        with patch.object(config, "RATE_LIMIT_PER_MINUTE", 1), \
             patch.object(config, "RATE_LIMIT_ENABLED", True):
            assert ratelimit.check("1.1.1.1").allowed
            assert ratelimit.check("2.2.2.2").allowed, "one caller's use must not limit another"

    def test_cost_counts_as_several_requests(self, fake_redis):
        """Generation is the expensive call, so /ask spends more of the budget than a read."""
        with patch.object(config, "RATE_LIMIT_PER_MINUTE", 4), \
             patch.object(config, "RATE_LIMIT_ENABLED", True):
            assert ratelimit.check("1.2.3.4", cost=3).allowed
            assert ratelimit.check("1.2.3.4", cost=3).allowed is False

    def test_the_window_expires(self, fake_redis):
        """A new window is a new key, so an exhausted caller recovers without anything resetting it."""
        with patch.object(config, "RATE_LIMIT_PER_MINUTE", 1), \
             patch.object(config, "RATE_LIMIT_ENABLED", True):
            assert ratelimit.check("1.2.3.4").allowed
            assert ratelimit.check("1.2.3.4").allowed is False
            with patch.object(ratelimit, "_window_start", return_value=int(time.time()) + 60):
                assert ratelimit.check("1.2.3.4").allowed

    def test_every_key_gets_a_ttl(self, fake_redis):
        """A key without a TTL would ban a caller until Redis was flushed by hand."""
        with patch.object(config, "RATE_LIMIT_ENABLED", True):
            ratelimit.check("1.2.3.4")
        assert fake_redis.expires, "the counter must expire on its own"
        assert all(ttl == config.RATE_LIMIT_WINDOW_S for ttl in fake_redis.expires.values())


class TestDeviceBuckets:
    def test_two_devices_behind_one_ip_do_not_share_a_bucket(self, fake_redis):
        """The NAT case: one colleague's loop must not rate-limit the whole office."""
        with patch.object(config, "RATE_LIMIT_PER_MINUTE", 100), \
             patch.object(config, "RATE_LIMIT_DEVICE_PER_MINUTE", 1), \
             patch.object(config, "RATE_LIMIT_ENABLED", True):
            assert ratelimit.check("10.0.0.1", "device-a").allowed
            assert ratelimit.check("10.0.0.1", "device-a").allowed is False
            assert ratelimit.check("10.0.0.1", "device-b").allowed, "a second device is a second bucket"

    def test_a_forged_device_id_cannot_exceed_the_ip_ceiling(self, fake_redis):
        """The reason the IP bucket survives alongside the device bucket."""
        with patch.object(config, "RATE_LIMIT_PER_MINUTE", 3), \
             patch.object(config, "RATE_LIMIT_DEVICE_PER_MINUTE", 100), \
             patch.object(config, "RATE_LIMIT_ENABLED", True):
            verdicts = [ratelimit.check("10.0.0.1", f"forged-{i}").allowed for i in range(5)]
        assert verdicts == [True, True, True, False, False]

    def test_the_stricter_bucket_decides(self, fake_redis):
        with patch.object(config, "RATE_LIMIT_PER_MINUTE", 100), \
             patch.object(config, "RATE_LIMIT_DEVICE_PER_MINUTE", 2), \
             patch.object(config, "RATE_LIMIT_ENABLED", True):
            ratelimit.check("10.0.0.1", "d1")
            decision = ratelimit.check("10.0.0.1", "d1")
        assert decision.limit == 2, "the reported limit is the one that will be hit first"

    @pytest.mark.parametrize("raw,expected", [
        ("  Device-A  ", "device-a"),   # trimmed and case-folded: one device, one bucket
        ("DEVICE-A", "device-a"),
        ("a_b-1", "a_b-1"),
        ("", None),
        (None, None),
        ("has space", None),            # anything that could be read as structure is refused
        ("a:b", None),                  # the Redis key separator
        ("a\nb", None),
        ("../etc", None),
    ])
    def test_device_ids_are_normalised_or_refused(self, raw, expected):
        assert ratelimit.device_id(raw) == expected

    def test_an_over_long_device_id_is_truncated_not_rejected(self):
        assert len(ratelimit.device_id("x" * 500)) == 64


class TestDegradation:
    def test_redis_down_allows_the_request(self):
        """A limiter is an optional dependency: it must not turn a Redis blip into an outage."""
        with patch.object(ratelimit, "_redis", return_value=None), \
             patch.object(config, "RATE_LIMIT_ENABLED", True):
            assert ratelimit.check("1.2.3.4").allowed

    def test_a_redis_error_mid_check_allows_the_request(self, fake_redis):
        with patch.object(fake_redis, "pipeline", side_effect=ConnectionError("gone")), \
             patch.object(config, "RATE_LIMIT_ENABLED", True):
            assert ratelimit.check("1.2.3.4").allowed

    def test_disabled_means_no_counting(self, fake_redis):
        with patch.object(config, "RATE_LIMIT_ENABLED", False):
            assert all(ratelimit.check("1.2.3.4").allowed for _ in range(1000))
        assert not fake_redis.store, "a disabled limiter must not touch Redis at all"

    def test_a_missing_ip_still_gets_a_bucket(self, fake_redis):
        """An unidentifiable caller is limited, not exempted."""
        with patch.object(config, "RATE_LIMIT_PER_MINUTE", 1), \
             patch.object(config, "RATE_LIMIT_ENABLED", True):
            assert ratelimit.check(None).allowed
            assert ratelimit.check(None).allowed is False


class TestDecisionHeaders:
    def test_allowed_responses_advertise_the_budget(self, fake_redis):
        with patch.object(config, "RATE_LIMIT_ENABLED", True):
            headers = ratelimit.check("1.2.3.4").headers()
        assert {"RateLimit-Limit", "RateLimit-Remaining", "RateLimit-Reset"} <= headers.keys()
        assert "retry-after" not in headers, "nothing to retry: the request was allowed"

    def test_a_refusal_carries_retry_after(self, fake_redis):
        with patch.object(config, "RATE_LIMIT_PER_MINUTE", 1), \
             patch.object(config, "RATE_LIMIT_ENABLED", True):
            ratelimit.check("1.2.3.4")
            headers = ratelimit.check("1.2.3.4").headers()
        assert int(headers["retry-after"]) >= 1, "retry-after must never be 0: that invites an instant retry"


# ---------------------------------------------------------------- provider failures


class TestQuotaVersusRateLimit:
    """The distinction that matters: both are 429, and they mean opposite things to a user."""

    def test_a_daily_quota_is_not_reported_as_transient(self):
        failure = describe_failure(_rate_limit_error(
            "Rate limit reached for model `llama-3.3-70b` in organization org_01abc on "
            "tokens per day (TPD): Limit 100000, Used 100000"))
        assert failure.kind == "provider_quota_exhausted"
        assert failure.retryable is False, "telling a user to retry sends them into a loop that cannot win"

    def test_a_per_minute_limit_is_transient(self):
        failure = describe_failure(_rate_limit_error(
            "Rate limit reached: 30 requests per minute", retry_after="12"))
        assert failure.kind == "provider_rate_limited"
        assert failure.retryable is True
        assert failure.retry_after_s == 12

    def test_a_very_long_retry_after_is_read_as_a_quota(self):
        """Some providers say nothing useful in the body, only 'come back in nine hours'."""
        failure = describe_failure(_rate_limit_error("Too many requests", retry_after="32400"))
        assert failure.kind == "provider_quota_exhausted"

    def test_an_exhausted_quota_says_what_still_works(self):
        failure = describe_failure(_rate_limit_error("insufficient_quota"))
        assert "search" in failure.message.lower(), \
            "a dead end is worse than a dead end with a way around it"


class TestNoInternalDetailLeaks:
    """The provider's own wording names the model, the organisation and the plan's size."""

    LEAKY = ("Rate limit reached for model `llama-3.3-70b-versatile` in organization "
             "org_01jx7y of plan `free` on tokens per day (TPD): Limit 100000, Used 100000, "
             "Requested 2310. Visit https://console.provider.test/billing to upgrade.")

    @pytest.mark.parametrize("secret", ["llama-3.3-70b-versatile", "org_01jx7y", "100000",
                                        "console.provider.test", "free"])
    def test_the_message_repeats_nothing_from_the_provider(self, secret):
        assert secret not in describe_failure(_rate_limit_error(self.LEAKY)).message

    def test_an_auth_failure_never_mentions_the_key(self):
        exc = AuthenticationError("Incorrect API key provided: gsk_abc123DEF",
                                  response=_response(401), body=None)
        failure = describe_failure(exc)
        assert "gsk_abc123DEF" not in failure.message
        assert failure.status == 503, "a user cannot fix a key; this is not their 401"
        assert failure.retryable is False


class TestEveryFailureIsClassified:
    @pytest.mark.parametrize("exc,kind,status", [
        (APITimeoutError(request=httpx.Request("POST", "https://p.test")), "provider_timeout", 504),
        (APIConnectionError(request=httpx.Request("POST", "https://p.test")), "provider_unreachable", 503),
        (InternalServerError("boom", response=_response(500), body=None), "provider_unavailable", 502),
        (BadRequestError("nope", response=_response(400), body=None), "provider_rejected", 502),
    ])
    def test_known_failures(self, exc, kind, status):
        failure = describe_failure(exc)
        assert (failure.kind, failure.status) == (kind, status)

    def test_a_context_overflow_tells_the_user_what_to_change(self):
        exc = BadRequestError("This model's maximum context length is 8192 tokens",
                              response=_response(400), body=None)
        failure = describe_failure(exc)
        assert failure.kind == "context_too_long"
        assert "specific" in failure.message or "passages" in failure.message

    def test_an_unknown_exception_still_produces_a_usable_message(self):
        """No failure may reach a user as a traceback, including one we did not anticipate."""
        failure = describe_failure(RuntimeError("something nobody predicted"))
        assert failure.kind == "provider_error"
        assert "something nobody predicted" not in failure.message
        assert failure.message.endswith(".")

    def test_every_message_is_a_sentence_without_jargon(self):
        for exc in (_rate_limit_error("tokens per day"), _rate_limit_error("slow down", "5"),
                    APITimeoutError(request=httpx.Request("POST", "https://p.test")),
                    RuntimeError("x")):
            message = describe_failure(exc).message
            assert message[0].isupper() and message.endswith(".")
            assert not any(j in message.lower() for j in ("429", "http", "exception", "null", "none"))


class TestRetryAfterParsing:
    @pytest.mark.parametrize("raw,expected", [
        ("12", 12),
        ("0.4", 1),       # never 0: an immediate retry is just a second refusal
        ("0", 1),
        ("not-a-number", None),
        (None, None),
    ])
    def test_retry_after(self, raw, expected):
        assert describe_failure(_rate_limit_error("slow down", raw)).retry_after_s == expected


# ---------------------------------------------------------------- through the API


@pytest.fixture
def client(fake_redis, monkeypatch):
    import api

    # Same shape as tests/test_api_conversations.py: stub the warm-up (it would load every model)
    # and stay out of the lifespan, so these tests need no provider key and no Postgres.
    monkeypatch.setattr(api, "warm_up", lambda *a, **k: {})
    api.app.state.warm_up_s = {}   # the lifespan would set this; /health reads it
    with patch.object(config, "RATE_LIMIT_ENABLED", True):
        yield TestClient(api.app, raise_server_exceptions=False)


class TestThroughTheApi:
    def test_a_refusal_uses_the_error_envelope(self, client, fake_redis):
        with patch.object(config, "RATE_LIMIT_PER_MINUTE", 1), \
             patch.object(config, "RATE_LIMIT_DEVICE_PER_MINUTE", 1):
            client.get("/documents")
            response = client.get("/documents")

        assert response.status_code == 429
        body = response.json()
        assert body["ok"] is False
        assert body["error"]["type"] == "rate_limited"
        assert body["error"]["request_id"], "a refusal is still traceable"
        assert "retry-after" in response.headers

    def test_health_is_never_limited(self, client):
        """A limiter that can make a service look down has made things worse."""
        with patch.object(config, "RATE_LIMIT_PER_MINUTE", 1), \
             patch.object(config, "RATE_LIMIT_DEVICE_PER_MINUTE", 1):
            for _ in range(5):
                assert client.get("/health").status_code == 200

    def test_allowed_responses_carry_the_budget_headers(self, client):
        response = client.get("/documents")
        assert "RateLimit-Remaining" in response.headers

    def test_a_provider_quota_failure_reaches_the_client_as_429_not_500(self, client):
        with patch("api._run", side_effect=_rate_limit_error("tokens per day (TPD): Limit 100000")):
            response = client.post("/ask", json={"question": "anything"})

        assert response.status_code == 429
        error = response.json()["error"]
        assert error["type"] == "provider_quota_exhausted", "distinct from our own rate_limited"
        assert "100000" not in error["detail"]
        assert "daily usage limit" in error["detail"].lower()
