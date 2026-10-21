"""Provider-agnostic LLM access.

Groq, OpenAI, Ollama, vLLM… all speak the OpenAI chat API, so one client covers them;
the provider is picked in .env (LLM_PROVIDER, see rag/config.py). Error classes are
re-exported so callers never import a provider SDK directly.
"""
from functools import lru_cache

from openai import (  # noqa: F401  (re-exported for callers)
    APIConnectionError,
    APIError,
    APIStatusError,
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
    return OpenAI(api_key=config.LLM_API_KEY, base_url=config.LLM_BASE_URL, max_retries=_max_retries)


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
