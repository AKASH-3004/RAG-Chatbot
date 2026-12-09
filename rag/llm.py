"""Provider-agnostic LLM access.

Groq, OpenAI, Ollama, vLLM… all speak the OpenAI chat API, so one client covers them;
the provider is picked in .env (LLM_PROVIDER, see rag/config.py). Error classes are
re-exported so callers never import a provider SDK directly.
"""
from dataclasses import dataclass
from functools import lru_cache

from openai import (  # noqa: F401  (re-exported for callers)
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)

from rag import config

_max_retries = 2


def set_max_retries(n: int) -> None:
    """SDK retries on 429 sleep *inside* the timed call. Evals set 0 and wait outside instead."""
    global _max_retries
    _max_retries = n
    client.cache_clear()


@lru_cache(maxsize=1)
def client() -> OpenAI:
    if not config.LLM_API_KEY:
        raise SystemExit(f"{config.LLM_KEY_ENV} missing for LLM_PROVIDER={config.LLM_PROVIDER} — set it in .env")
    # An explicit timeout, because the SDK default is 600 s read: with retries that is half an
    # hour on one request, long after the client that asked has gone. A timeout surfaces as
    # APITimeoutError, which `describe_failure` already turns into a 504 a user can act on.
    return OpenAI(api_key=config.LLM_API_KEY, base_url=config.LLM_BASE_URL,
                  max_retries=_max_retries, timeout=config.LLM_TIMEOUT_S)


def chat(messages: list[dict], model: str, temperature: float = 0.0, max_tokens: int | None = None,
         json_mode: bool = False) -> tuple[str, dict]:
    """One chat completion → (text, token usage)."""
    kwargs = {"model": model, "messages": messages, "temperature": temperature}
    if max_tokens:
        kwargs["max_completion_tokens"] = max_tokens
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    resp = client().chat.completions.create(**kwargs)
    usage = {"prompt_tokens": resp.usage.prompt_tokens, "completion_tokens": resp.usage.completion_tokens}
    return resp.choices[0].message.content, usage


def list_models() -> list[str]:
    """Chat models available to this key (speech / moderation models filtered out)."""
    skip = ("whisper", "tts", "playai", "orpheus", "guard", "embedding", "dall-e", "moderation")
    return sorted(m.id for m in client().models.list().data if not any(s in m.id for s in skip))


# ---------------- Failures, in words a user can act on ----------------
#
# A provider's own message is written for whoever holds the account, not for whoever asked the
# question: "Rate limit reached for model `llama-3.3-70b` in organization org_01abc on tokens per
# day (TPD): Limit 100000, Used 100000" tells a user nothing they can do, and leaks the model,
# the organisation id and the plan's size while it does so. Every caller — API, UI, CLI — needs
# the same two things instead: what happened in plain language, and whether waiting will help.
#
# This lives here because this module already owns provider errors; the alternative was a
# per-caller `except` ladder in three places, each drifting from the others.


@dataclass(frozen=True)
class Failure:
    """One provider failure, classified for a human and for a client."""
    kind: str          # stable slug, for branching and for logs
    message: str       # written for the person who asked the question
    status: int        # the HTTP status this should become
    retry_after_s: int | None   # None when waiting will not help
    transient: bool    # whether retrying the same request could succeed

    @property
    def retryable(self) -> bool:
        return self.transient


def describe_failure(exc: Exception) -> Failure:
    """Turn a provider exception into something safe and useful to show a user.

    The distinction that matters most is *quota exhausted* vs *too fast*, because they look
    almost identical on the wire (both are 429) and mean opposite things to a user: one clears
    in seconds by waiting, the other does not clear today at all. Telling someone to "try again
    in a moment" when the daily quota is gone sends them into a retry loop that cannot succeed.
    """
    if isinstance(exc, AuthenticationError):
        # Never surface the key, the org or the provider's wording: a user cannot fix this, and
        # whoever can is reading the log, not the response.
        return Failure("provider_unauthorised",
                       "The service is not configured correctly, so answers are unavailable. "
                       "This needs an administrator — it will not fix itself by retrying.",
                       status=503, retry_after_s=None, transient=False)

    if isinstance(exc, RateLimitError):
        retry_after = _retry_after(exc)
        if _is_quota_exhausted(exc):
            return Failure("provider_quota_exhausted",
                           "The daily usage limit for the language model has been reached, so "
                           "new answers cannot be generated until it resets. Searching your "
                           "documents still works — you can retrieve the relevant passages and "
                           "read them directly.",
                           status=429, retry_after_s=retry_after, transient=False)
        return Failure("provider_rate_limited",
                       "The service is busy right now. Please wait "
                       f"{_in_words(retry_after)} and ask again — your question was not lost.",
                       status=429, retry_after_s=retry_after, transient=True)

    if isinstance(exc, APITimeoutError):
        return Failure("provider_timeout",
                       "The language model took too long to answer. Please try again — if it "
                       "keeps happening, a shorter question usually goes through.",
                       status=504, retry_after_s=None, transient=True)

    if isinstance(exc, APIConnectionError):
        return Failure("provider_unreachable",
                       "The language model could not be reached, so an answer cannot be written "
                       "just now. Searching your documents is unaffected.",
                       status=503, retry_after_s=None, transient=True)

    if isinstance(exc, APIStatusError):
        status = exc.status_code
        if status == 413 or isinstance(exc, BadRequestError) and _is_context_overflow(exc):
            # Actionable, and the user genuinely can act: fewer passages or a shorter question.
            return Failure("context_too_long",
                           "This question needed more context than the model can read at once. "
                           "Try a more specific question, or lower the number of passages used.",
                           status=413, retry_after_s=None, transient=False)
        if status >= 500:
            return Failure("provider_unavailable",
                           "The language model service is having problems. Please try again in "
                           "a few minutes.",
                           status=502, retry_after_s=None, transient=True)
        return Failure("provider_rejected",
                       "The language model rejected this request, so no answer was produced.",
                       status=502, retry_after_s=None, transient=False)

    return Failure("provider_error",
                   "An answer could not be generated just now. Please try again in a moment.",
                   status=502, retry_after_s=None, transient=True)


# A provider says "quota" in the body, not in the status: 429 covers both "slow down" and "you
# are out until tomorrow". These are the words the OpenAI-compatible providers actually use;
# matching is substring-based and deliberately conservative, because the fallback (treating an
# exhausted quota as a transient rate limit) is the safer wrong answer of the two — it tells the
# user to wait, which is true but incomplete, rather than declaring a recoverable blip permanent.
_QUOTA_MARKERS = ("tokens per day", "requests per day", "tpd", "rpd", "quota",
                  "insufficient_quota", "billing", "credit", "spending limit")

# "Waiting a day" is not a sensible retry-after to hand a client; past this it is reported as a
# quota problem with no retry-after rather than a countdown nobody will sit through.
_MAX_SENSIBLE_RETRY_S = 3600


def _is_quota_exhausted(exc: Exception) -> bool:
    text = f"{getattr(exc, 'message', '')} {exc}".lower()
    if any(marker in text for marker in _QUOTA_MARKERS):
        return True
    # Some providers say nothing useful in the body but ask for a very long wait, which only
    # ever means a daily budget rather than a per-minute burst.
    retry_after = _retry_after(exc)
    return retry_after is not None and retry_after > _MAX_SENSIBLE_RETRY_S


def _is_context_overflow(exc: Exception) -> bool:
    text = f"{getattr(exc, 'message', '')} {exc}".lower()
    return any(m in text for m in ("context length", "context_length", "too many tokens",
                                   "maximum context", "reduce the length"))


def _retry_after(exc: Exception) -> int | None:
    """The provider's own `retry-after`, in whole seconds, when it gave one."""
    response = getattr(exc, "response", None)
    raw = response.headers.get("retry-after") if response is not None else None
    if raw is None:
        return None
    try:
        # Round up: telling a client to retry in 0 s invites an immediate second rejection.
        return max(1, int(float(raw) + 0.999))
    except (TypeError, ValueError):
        return None


def _in_words(seconds: int | None) -> str:
    """A wait a person can act on, rather than a number they have to interpret."""
    if seconds is None:
        return "a moment"
    if seconds < 60:
        return f"about {seconds} second{'s' if seconds != 1 else ''}"
    minutes = round(seconds / 60)
    return f"about {minutes} minute{'s' if minutes != 1 else ''}"
