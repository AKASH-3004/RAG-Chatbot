"""HTTP API for the RAG pipeline. Swagger UI: http://localhost:8000/docs · ReDoc: /redoc

  .venv/bin/uvicorn api:app --reload                     # run (dev)
  .venv/bin/python api.py --export-openapi docs/openapi.json   # write the OpenAPI spec to a file

Request settings are generated from RagSettings, so the API, the UI and the evals share one
definition (and its field docs become the Swagger descriptions).
"""

import json
import re
import sys
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict, fields, replace
from datetime import datetime
from pathlib import Path
from typing import Literal

from celery.result import AsyncResult
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field, HttpUrl, create_model, model_validator

from rag import cache, config, facts, http, memory, ratelimit
from rag.embedder import embed_cache_info
from rag.http import ErrorResponse, Meta
from rag.ingest import IngestOptions, _readable_formats, remove_documents
from rag.llm import APIError, describe_failure, list_models
from rag.loaders import SUPPORTED
from rag.logger import get_logger
from rag.pipeline import RagResult, answer, warm_up
from rag.settings import RagSettings
from rag.store import get_store, index_stats
from rag.tasks import celery_app, ingest_paths, ingest_urls, rebuild_index, safe_filename

log = get_logger("api")

# ---------------- Models (these are the Swagger schemas) ----------------

# Every RagSettings field, optional: omitted fields keep the server defaults from rag/config.py.
# Fields that are nullable in RagSettings (reranker, system_prompt) accept an explicit null.
#
# The declaration's `range` and `choices` become real Pydantic constraints, not just a Swagger
# note: an earlier version carried only `description`, so the UI drew a 1-20 slider for `top_k`
# while the API accepted 100000 — a bound that exists in the metadata and nowhere else is a
# documented constraint that is not enforced. A closed set becomes `Literal`, which is also what
# turns an unknown `reranker` model name into a 422 instead of a 500 from deep inside the loader.
def _constraints(f) -> dict:
    low_high = f.metadata.get("range")
    return {"ge": low_high[0], "le": low_high[1]} if low_high else {}


def _override_type(f):
    choices = f.metadata.get("choices")
    # `reranker` is `str | None` with choices: null is "no reranker", a real value in the set.
    return (Literal[tuple(choices)] | None) if choices else (f.type | None)


SettingsOverride = create_model(
    "SettingsOverride",
    **{f.name: (_override_type(f),
                Field(None, description=f.metadata.get("doc"), **_constraints(f)))
       for f in fields(RagSettings)},
)


class Envelope[DataT](BaseModel):
    """Every successful response. Failures use the same `ok` flag with an `error` object instead
    (see `rag/http.py`), so a client parses one shape either way."""

    ok: bool = Field(True, description="Always true here; failures set it to false.")
    data: DataT
    meta: Meta


# Session and user ids become database keys and a Redis key, so they are constrained here rather
# than trusted: the pattern matches `memory.valid_session_id`, and the length matches the column.
_ID_PATTERN = r"^[A-Za-z0-9_-]+$"
_ID_MAX = 128


class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=config.MAX_QUESTION_CHARS,
        description="The user's question.",
        examples=["Does the spread operator create a deep copy?"],
    )
    settings: SettingsOverride | None = Field(None, description="Optional per-request overrides.")
    session_id: str | None = Field(
        None,
        min_length=1,
        max_length=_ID_MAX,
        pattern=_ID_PATTERN,
        description="Continue a conversation: earlier turns are loaded, a follow-up is resolved "
        "against them, and this turn is recorded. Omit it on the first request and "
        "use the `session_id` the response returns. An unknown id starts a fresh "
        "conversation rather than failing, so a client that lost its id keeps working.",
        examples=["3f2a9c1d4e5b6a7c8d9e0f1a2b3c4d5e"],
    )
    user_id: str | None = Field(
        None,
        min_length=1,
        max_length=_ID_MAX,
        pattern=_ID_PATTERN,
        description="Who is asking. Durable facts learned about this user in earlier "
        "conversations are added to the prompt as context — they shape how an answer "
        "is written, never what it says, and cannot be cited. Independent of "
        "`session_id`, so a returning user is personalised from their first turn. "
        "**There is no authentication**, so this is whatever the caller claims — do "
        "not treat it as an identity.",
        examples=["akash"],
    )


class ChunkOut(BaseModel):
    chunk_id: str = Field(..., description="'<source>::<n>'; merged passages join ids with '+'.")
    source: str = Field(..., description="Document the chunk came from.")
    score: float = Field(
        ...,
        description="Reranker score, RRF score or similarity, depending on settings.",
    )
    ranks: dict = Field(
        ...,
        description="Where each stage ranked it, e.g. {'dense': 2, 'lexical': 1, 'rerank': 1}.",
    )
    text: str = Field(..., description="The text the LLM received.")


class AskResponse(BaseModel):
    answer: str | None = Field(..., description="LLM answer; null for /retrieve.")
    route: str = Field(
        "retrieval",
        description="'retrieval' (documents) or 'sql' (spreadsheet aggregation).",
    )
    semantic_match: dict = Field(
        default_factory=dict,
        description="Set when a similar question's cached answer was reused: {'question': ..., 'similarity': ...}.",
    )
    sql: dict = Field(
        default_factory=dict,
        description="SQL route only: {'query': ..., 'rows': [...]}.",
    )
    citations: dict = Field(
        ...,
        description="{'cited': [chunk_id...], 'invalid': [n...]} parsed from [n] markers.",
    )
    chunks: list[ChunkOut] = Field(..., description="Passages sent to the LLM, best first.")
    timings_s: dict = Field(
        ...,
        description="Seconds per stage: embed, dense, lexical, rerank, context, generation, total.",
    )
    usage: dict = Field(..., description="LLM token usage.")
    settings: dict = Field(..., description="Effective settings after applying overrides.")
    session_id: str | None = Field(
        None,
        description="The conversation this turn belongs to; send it back to continue. Null "
        "when memory is off. It may differ from the id you sent: an idle session "
        "is rolled over to a new one, and `memory.resumed` says so.",
    )
    rewritten: str | None = Field(
        None,
        description="The standalone question retrieval actually ran, set **only** when it "
        "differed from what the user typed. `answer` still answers their "
        "question — this is here so a bad rewrite is visible rather than silent.",
    )
    memory: dict = Field(
        default_factory=dict,
        description="{'turns_used': how many earlier turns reached the prompt, "
        "'resumed': whether this id was rolled over after going idle}.",
    )


class TurnOut(BaseModel):
    turn_index: int = Field(..., description="0-based position in the conversation.")
    question: str = Field(..., description="What the user typed.")
    answer: str | None = Field(..., description="The answer given, or null if generation was skipped.")
    rewritten: str | None = Field(..., description="The standalone question retrieval ran, when it differed.")
    cited: list[str] = Field(..., description="Chunk ids the answer cited.")
    route: str = Field(..., description="'retrieval', 'sql' or 'smalltalk'.")


class ConversationOut(BaseModel):
    session_id: str
    turns: list[TurnOut] = Field(..., description="Every stored turn, oldest first.")


class FactOut(BaseModel):
    """One durable fact, with the validity window that says whether it still holds."""

    fact: str = Field(..., description="The statement, as it reaches a prompt.")
    kind: str = Field(..., description="'preference', 'context' or 'correction'.")
    live: bool = Field(
        ...,
        description="Whether this fact is currently true and reaches prompts. "
        "A superseded fact is kept, not deleted, so 'why did you "
        "think that?' has an answer.",
    )
    valid_from: datetime | None = Field(..., description="When the fact was first recorded.")
    valid_to: datetime | None = Field(..., description="When it was superseded; null while live.")
    session_id: str | None = Field(
        ...,
        description="The conversation it was learned from, or null if that conversation has since been deleted.",
    )
    turn_index: int | None = Field(..., description="Which turn of that conversation taught it.")


class FactsOut(BaseModel):
    user_id: str
    facts: list[FactOut] = Field(..., description="Newest first, superseded ones included.")
    live_count: int = Field(..., description="How many of them currently reach a prompt.")


class ChunkingOptions(BaseModel):
    """How to split documents. Bounds are enforced here so a bad value is a 422 at the edge
    rather than a failure three stages into a background job."""

    chunking: Literal["fixed_words", "structure", "parent_child"] = Field(
        config.CHUNKING,
        description="structure: markdown sections · parent_child: small children, "
        "parent sections sent to the LLM · fixed_words: N words with overlap.",
    )
    images: Literal["none", "ocr", "vision"] = Field(
        config.IMAGE_MODE,
        description="Images in PDF/DOCX: none = drop, ocr = text inside them (Tesseract), "
        "vision = + a VISION_MODEL description (charts, diagrams).",
    )
    # The embedder and rerankers truncate at 512 tokens, so a larger chunk silently loses its tail
    max_tokens: int = Field(
        config.CHUNK_MAX_TOKENS,
        ge=64,
        le=512,
        description="structure/parent_child: tokens per chunk (parent).",
    )
    child_tokens: int = Field(
        config.CHILD_MAX_TOKENS,
        ge=32,
        le=512,
        description="parent_child: tokens per child.",
    )
    headers: bool = Field(config.CHUNK_HEADERS, description="Prepend 'Section: Doc > Heading' to chunks.")
    size: int = Field(
        config.CHUNK_SIZE_WORDS,
        ge=20,
        le=2000,
        description="fixed_words: words per chunk.",
    )
    overlap: int = Field(
        config.CHUNK_OVERLAP_WORDS,
        ge=0,
        le=500,
        description="fixed_words: overlapping words.",
    )

    @model_validator(mode="after")
    def _overlap_fits_in_a_chunk(self) -> "ChunkingOptions":
        if self.chunking == "fixed_words" and self.overlap >= self.size:
            raise ValueError("Overlap must be smaller than the chunk size, otherwise the document cannot be split.")
        return self

    def to_ingest_options(self) -> IngestOptions:
        return IngestOptions(
            chunking=self.chunking,
            image_mode=self.images,
            size=self.size,
            overlap=self.overlap,
            max_tokens=self.max_tokens,
            child_tokens=self.child_tokens,
            headers=self.headers,
        )


class IngestRequest(ChunkingOptions):
    """Options for a full rebuild from `data/raw/`."""


class IngestUrlsRequest(ChunkingOptions):
    urls: list[HttpUrl] = Field(
        ...,
        min_length=1,
        max_length=config.MAX_URLS_PER_JOB,
        description=f"Documents to download and ingest (max {config.MAX_URLS_PER_JOB}). "
        "Each must end in a supported extension.",
        examples=[["https://example.com/handbook.pdf"]],
    )

    @model_validator(mode="after")
    def _urls_are_unique(self) -> "IngestUrlsRequest":
        seen = [str(u) for u in self.urls]
        if len(set(seen)) != len(seen):
            raise ValueError("The same link appears more than once. Please send each link only once.")
        return self

    @model_validator(mode="after")
    def _urls_point_at_supported_files(self) -> "IngestUrlsRequest":
        # Reject an unsupported extension here, at the edge, not deep in the worker: the worker's
        # own check (`_download`) still stands as the authority, but catching it in Pydantic turns a
        # buried per-URL failure into one 422 that names *every* bad link at once. `safe_filename`
        # is what the worker uses to derive the name, so the two agree on what the extension is.
        bad = [str(u) for u in self.urls
               if Path(safe_filename(str(u))).suffix.lower() not in SUPPORTED]
        if bad:
            listed = ", ".join(bad)
            raise ValueError(f"These links do not point at a supported file ({_readable_formats()}): {listed}")
        return self


class JobAccepted(BaseModel):
    job_id: str = Field(..., description="Poll /jobs/{job_id} for progress and the result.")
    status: str = Field("queued", description="Always 'queued' here.")
    documents: list[str] | None = Field(None, description="What the job will process.")


class JobStatus(BaseModel):
    job_id: str
    status: Literal["queued", "running", "succeeded", "failed"] = Field(
        ...,
        description="'running' carries `progress`; 'succeeded' carries `result`; 'failed' carries `error`.",
    )
    progress: dict | None = Field(None, description="Stage and counts while running.")
    result: dict | None = Field(
        None,
        description="Documents ingested, chunks added, URLs that failed, and — when the same "
        "content was already indexed under another name — `duplicates` plus a "
        "readable `message`. A duplicate is reported, not rejected: re-uploading "
        "the *same* name is how an edited document is re-ingested.",
    )
    error: str | None = Field(None, description="Why the job failed.")


class DeleteDocumentsRequest(BaseModel):
    documents: list[str] = Field(
        ...,
        min_length=1,
        max_length=100,
        description="Document names as reported by GET /documents.",
    )


# ---------------- App ----------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load models / connect before serving, so the first request isn't slow
    app.state.warm_up_s = warm_up()
    yield


# Documented once and attached to every route, so the error contract appears in Swagger next to
# each endpoint rather than only in prose.
ERROR_RESPONSES = {
    400: {
        "model": ErrorResponse,
        "description": "Invalid setting or unsupported value.",
    },
    422: {
        "model": ErrorResponse,
        "description": "Request body failed validation; `errors` lists each field.",
    },
    429: {
        "model": ErrorResponse,
        "description": "Too many requests — either this caller's own limit "
        "(`type: rate_limited`) or the LLM provider's (`type: provider_rate_limited` / "
        "`provider_quota_exhausted`). Both carry `retry-after`.",
    },
    500: {
        "model": ErrorResponse,
        "description": "Unexpected failure; quote `request_id` when reporting it.",
    },
    503: {
        "model": ErrorResponse,
        "description": "A dependency (vector store, LLM provider) is unavailable.",
    },
}

app = FastAPI(
    title="RAG Learning API",
    version="1.0.0",
    description="Hybrid retrieval + reranking + grounded generation with citations. "
    "Vector store and LLM provider are chosen in `.env` (`VECTOR_STORE`, `LLM_PROVIDER`).",
    lifespan=lifespan,
    responses=ERROR_RESPONSES,
)


# Request ids, timing, and every failure in the shared envelope (see rag/http.py).
# ValueError is a client error here: the pipeline raises it for unknown modes/backends/styles.
http.install(
    app,
    unexpected_handlers={ValueError: 400},
    cors_origins=config.CORS_ORIGINS,
    security_headers=config.SECURITY_HEADERS_ENABLED,
)


@app.middleware("http")
async def _rate_limit(request: Request, call_next):
    """Count this request against the caller's budget before any work is done.

    Middleware rather than a per-route dependency so a new endpoint is limited by default:
    forgetting to add a decorator is exactly how an unmetered hole appears. Reads are cheap and
    generation is not, so `/ask` costs more than one request (RATE_LIMIT_GENERATE_COST).
    """
    if request.method == "OPTIONS" or request.url.path in _UNLIMITED_PATHS:
        return await call_next(request)

    cost = config.RATE_LIMIT_GENERATE_COST if request.url.path in _GENERATING_PATHS else 1
    decision = ratelimit.check(_client_ip(request), request.headers.get(ratelimit.DEVICE_HEADER),
                               cost=cost)
    if not decision.allowed:
        # Shaped here rather than raised: an exception from middleware does not reach FastAPI's
        # handlers, so this builds the same envelope directly.
        return _rate_limited(request, decision)

    response = await call_next(request)
    # Tell every caller where they stand, not only the ones who have gone over: a client that
    # can see `RateLimit-Remaining` can slow down before it is refused.
    response.headers.update(decision.headers())
    return response


# /health must answer while a caller is being limited — a monitor polling it is not abuse, and a
# limiter that can make a service look down has made things worse.
_UNLIMITED_PATHS = {"/health", "/docs", "/openapi.json", "/redoc"}
_GENERATING_PATHS = {"/ask"}


def _client_ip(request: Request) -> str | None:
    """The caller's address, honouring a proxy header only when configured to.

    X-Forwarded-For is client-controlled unless something trustworthy overwrites it, so trusting
    it without a proxy in front would hand every caller a fresh bucket per request.
    """
    if config.RATE_LIMIT_TRUST_FORWARDED and (forwarded := request.headers.get("x-forwarded-for")):
        # Left-most entry is the original client; the rest are proxies that appended themselves.
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else None


def _rate_limited(request: Request, decision: ratelimit.Decision):
    """This caller's own limit. Says what to do, not just that something was refused."""
    log.info("rate limited | %s %s | limit=%d retry_after=%ds",
             request.method, request.url.path, decision.limit, decision.retry_after_s)
    wait = decision.retry_after_s
    return http.error(
        request, 429,
        f"You have reached the limit of {decision.limit} requests per minute. "
        f"Please wait {wait} second{'s' if wait != 1 else ''} and try again.",
        title="Too many requests",
        headers=decision.headers(),
    )


@app.exception_handler(APIError)
async def upstream_error(request: Request, exc: APIError):
    """Turn a provider failure into something a user can act on.

    The provider's own text is written for the account holder and often names the model, the
    organisation and the plan's size — so it is logged, never returned. `describe_failure` says
    what happened in plain language and whether waiting will help; the status it chooses passes
    the *meaning* through (a 429 stays a 429) so clients still back off correctly.
    """
    failure = describe_failure(exc)
    log.warning("provider failure | %s | %s | %s", failure.kind, type(exc).__name__, exc)
    headers = {"retry-after": str(failure.retry_after_s)} if failure.retry_after_s else None
    return http.error(
        request, failure.status, failure.message,
        title="The answer service is unavailable",
        error_type=failure.kind,
        headers=headers,
    )


def _run(req: AskRequest, generate: bool, request_id: str | None = None) -> AskResponse:
    # exclude_unset (not exclude_none): an explicit null must reach the pipeline, e.g. {"reranker": null} = off
    overrides = req.settings.model_dump(exclude_unset=True) if req.settings else {}
    settings = RagSettings(**overrides)
    # A session_id is a request to have a conversation, so it turns memory on for this request
    # even when MEMORY_ENABLED is 0 — otherwise a client would send an id and silently get no
    # memory. An explicit `settings.memory: false` still wins, so the knob can override the id.
    if req.session_id and "memory" not in overrides:
        settings = replace(settings, memory=True)
    session_id = req.session_id or (memory.new_session_id() if settings.memory else None)
    result: RagResult = answer(
        req.question,
        settings,
        generate_answer=generate,
        session_id=session_id,
        user_id=req.user_id,
        # Into the query trace, so the id a user quotes reaches the timings and the retrieved
        # chunks, not only the HTTP log line.
        request_id=request_id,
    )
    return AskResponse(
        answer=result.answer,
        route=result.route,
        semantic_match=result.semantic_match,
        sql=result.sql,
        citations=result.citations,
        chunks=[
            ChunkOut(
                chunk_id=c.chunk_id,
                source=c.source,
                score=c.score,
                ranks=c.ranks,
                text=c.text,
            )
            for c in result.chunks
        ],
        timings_s=result.timings_s,
        usage=result.usage,
        settings=asdict(result.settings),
        session_id=result.session_id,
        rewritten=result.rewritten,
        memory=result.memory,
    )


@app.post(
    "/ask",
    response_model=Envelope[AskResponse],
    tags=["RAG"],
    summary="Answer a question (full RAG)",
)
def ask(req: AskRequest, request: Request):
    """Retrieve → rerank → assemble context → grounded LLM answer with `[n]` citations."""
    return http.success(_run(req, generate=True,
                             request_id=request.state.request_id), request)


@app.post(
    "/retrieve",
    response_model=Envelope[AskResponse],
    tags=["RAG"],
    summary="Retrieval only (no LLM call)",
)
def retrieve(req: AskRequest, request: Request):
    """Same pipeline without generation — see which chunks would be sent, at zero token cost."""
    return http.success(_run(req, generate=False,
                             request_id=request.state.request_id), request)


def _session_id_or_422(session_id: str) -> str:
    """Reject a malformed id before it reaches a query, with the same rule as `AskRequest`.

    A path parameter cannot carry Pydantic's constraints, so the check is explicit here: the id
    becomes a database key and a Redis key, and an unvalidated one is the SQL-injection shape the
    API rules call out.
    """
    if not memory.valid_session_id(session_id):
        raise HTTPException(422, "session_id must be 1-128 characters of letters, digits, '-' or '_'.")
    return session_id


@app.get(
    "/conversations/{session_id}",
    response_model=Envelope[ConversationOut],
    tags=["Conversations"],
    summary="Every turn of a conversation",
)
def get_conversation(session_id: str, request: Request):
    """The stored turns, oldest first — for a client rebuilding a chat view after a reload.

    Returns every turn, unlike the prompt window `/ask` uses, which keeps only the last
    `memory_window_turns`. A conversation that does not exist (or has expired) is a **404**: unlike
    `/ask`, where an unknown id simply starts fresh, asking *for* a conversation that is not there
    has no sensible empty answer.
    """
    turns = memory.turns_of(_session_id_or_422(session_id))
    if not turns:
        raise HTTPException(404, "No conversation with that id — it may have expired or been deleted.")
    return http.success(
        ConversationOut(
            session_id=session_id,
            turns=[
                TurnOut(
                    turn_index=t.turn_index,
                    question=t.question,
                    answer=t.answer,
                    rewritten=t.rewritten,
                    cited=t.cited,
                    route=t.route,
                )
                for t in turns
            ],
        ),
        request,
    )


@app.delete(
    "/conversations/{session_id}",
    tags=["Conversations"],
    summary="Delete a conversation",
)
def delete_conversation(session_id: str, request: Request):
    """Erase a conversation and all of its turns, from Postgres and from the Redis hot copy.

    **This exists for privacy, not convenience.** Turns are stored in plaintext — a follow-up
    cannot be resolved against a redacted question — so a user has to be able to delete them.
    `MEMORY_TTL_S` removes them eventually; this removes them now.

    Idempotent: deleting a conversation that is already gone is a 200 with `deleted: false`, so a
    retried delete does not fail.
    """
    deleted = memory.clear(_session_id_or_422(session_id))
    return http.success({"session_id": session_id, "deleted": deleted}, request)


def _user_id_or_422(user_id: str) -> str:
    """Reject a malformed id before it reaches a query, with the same rule as `AskRequest`.

    `facts.valid_user_id` rather than the pattern again: one charset for both id kinds, declared
    once in `rag/memory.py` and shared (see `facts.valid_user_id`).
    """
    if not facts.valid_user_id(user_id):
        raise HTTPException(422, "user_id must be 1-128 characters of letters, digits, '-' or '_'.")
    return user_id


@app.get(
    "/users/{user_id}/facts",
    response_model=Envelope[FactsOut],
    tags=["Users"],
    summary="What the system has concluded about a user",
)
def get_user_facts(user_id: str, request: Request):
    """Every fact stored about this user, newest first — superseded ones included.

    **This is the answer to "what do you know about me?", so it shows more than a prompt sees.**
    `/ask` is given only live facts, capped at `MEMORY_MAX_FACTS`; this returns the superseded ones
    too, with the window that closed them, because a fact that *stopped* being true is still
    something held about the user.

    An unknown user is an empty list and a **200**, not a 404: a user with no facts yet and a user
    who has never been seen are the same state here, and there is no account to be absent.

    Facts are learned by a background sweep after a conversation goes quiet, so a fact from the
    conversation happening right now will not be here yet.
    """
    stored = facts.all_of(_user_id_or_422(user_id))
    return http.success(
        FactsOut(
            user_id=user_id,
            facts=[
                FactOut(
                    fact=f.fact,
                    kind=f.kind,
                    live=f.valid_to is None,
                    valid_from=f.valid_from,
                    valid_to=f.valid_to,
                    session_id=f.session_id,
                    turn_index=f.turn_index,
                )
                for f in stored
            ],
            live_count=sum(1 for f in stored if f.valid_to is None),
        ),
        request,
    )


@app.delete("/users/{user_id}/facts", tags=["Users"], summary="Erase every fact about a user")
def delete_user_facts(user_id: str, request: Request):
    """Erase everything the system has concluded about this user. A real delete, not a supersede.

    **This exists for privacy, not convenience,** and it is the one place that does not keep
    history: superseding is for a fact that stopped being true, while this is for a fact that must
    stop existing. Nothing is left to audit afterwards, deliberately.

    Conversations are **not** touched — their turns are what facts were read from, and deleting
    them is `DELETE /conversations/{session_id}`. A fact can therefore be re-learned from a
    conversation that is still stored, the next time the sweep sees it: erase both to erase both.

    Idempotent: a user with nothing stored is a 200 with `deleted: 0`, so a retried delete does
    not fail.
    """
    removed = facts.forget(_user_id_or_422(user_id))
    return http.success({"user_id": user_id, "deleted": removed}, request)


@app.get("/index", tags=["Index"], summary="Current index stats")
def get_index(request: Request):
    """Doc/chunk counts and how the index was built (chunking, tokens per chunk, built_at…)."""
    return http.success(index_stats(), request)


@app.post(
    "/ingest",
    status_code=202,
    response_model=Envelope[JobAccepted],
    tags=["Index"],
    summary="Rebuild the index from data/raw (queued)",
)
def ingest(req: IngestRequest, request: Request):
    """Convert (PDF/DOCX/MD/TXT → Markdown), re-chunk and re-embed every document in `data/raw/`.
    **Replaces the whole index** for all users.

    Returns `202` with a job id: a full rebuild is minutes of work (convert, OCR, embed per
    document), far longer than an HTTP request should live. Poll `/jobs/{job_id}`.

    Only one rebuild runs at a time — the whole index is being replaced, so a second concurrent
    rebuild would race the first. A request made while one is running is rejected with `409`.
    """
    if _rebuild_is_running():
        raise HTTPException(
            409,
            "A full index rebuild is already running. Wait for it to finish (poll /index), "
            "then try again.",
        )
    options = IngestOptions(
        chunking=req.chunking,
        image_mode=req.images,
        size=req.size,
        overlap=req.overlap,
        max_tokens=req.max_tokens,
        child_tokens=req.child_tokens,
        headers=req.headers,
    )
    job = rebuild_index.delay(asdict(options))
    return http.success(JobAccepted(job_id=job.id), request, status_code=202)


def _rebuild_is_running() -> bool:
    """Peek at the rebuild lock so the API can reject a duplicate with a clean 409 up front.

    This is advisory — the worker's own `SET NX` is the real guard against two rebuilds (there is a
    narrow window between this check and the worker claiming the lock). If Redis is unreachable we
    report "not running" and let the worker be the authority, rather than blocking a legitimate
    rebuild on an infrastructure hiccup.
    """
    from rag import cache
    from rag.tasks import _REBUILD_LOCK_KEY

    client = cache._client()
    if client is None:
        return False
    try:
        return bool(client.exists(_REBUILD_LOCK_KEY))
    except Exception:
        return False


@app.get("/documents", tags=["Documents"], summary="Indexed documents")
def list_documents(request: Request):
    """Every document in the index with its chunk count — the names `DELETE /documents` expects."""
    sources = get_store().sources()
    return http.success(
        {
            "documents": [{"name": n, "chunks": c} for n, c in sources.items()],
            "total": len(sources),
        },
        request,
    )


@app.post(
    "/documents",
    status_code=202,
    response_model=Envelope[JobAccepted],
    tags=["Documents"],
    summary="Upload documents (queued)",
)
async def upload_documents(
    request: Request,
    files: list[UploadFile] = File(...),
    chunking: str = Form(config.CHUNKING),
    images: str = Form(config.IMAGE_MODE),
):
    """Upload one or more documents; they are **added to** the index, not replacing it.

    Returns `202` with a job id: converting, OCR and embedding take seconds to minutes, which is
    longer than an HTTP request should live. Poll `/jobs/{job_id}`.

    Each file is streamed to disk with a size cap, and the worker deletes it once its chunks are
    committed — the upload is a transfer artefact, not the system of record.
    """
    options = ChunkingOptions(chunking=chunking, images=images)
    if len(files) > config.MAX_UPLOAD_FILES:
        raise HTTPException(
            413,
            f"At most {config.MAX_UPLOAD_FILES} files per request, got {len(files)}.",
        )

    saved, names = [], []
    try:
        for upload in files:
            name = safe_filename(upload.filename or "")
            if Path(name).suffix.lower() not in SUPPORTED:
                raise HTTPException(
                    415,
                    f"{upload.filename!r}: unsupported type. Supported: {', '.join(SUPPORTED)}",
                )
            if name in names:
                raise HTTPException(409, f"{name!r} appears twice in this request.")
            saved.append(await _stage_upload(upload, name))
            names.append(name)
    except Exception:
        # Never leave half an upload behind for a job that will not run
        for path in saved:
            path.unlink(missing_ok=True)
        raise

    job = ingest_paths.delay([str(p) for p in saved], asdict(options.to_ingest_options()), names=names)
    return http.success(JobAccepted(job_id=job.id, documents=names), request, status_code=202)


@app.post(
    "/documents/urls",
    status_code=202,
    response_model=Envelope[JobAccepted],
    tags=["Documents"],
    summary="Ingest documents from URLs (queued)",
)
def ingest_from_urls(req: IngestUrlsRequest, request: Request):
    """Download documents and add them to the index. Returns `202` with a job id.

    A URL that fails to download is reported in the job result rather than failing the batch, so
    one dead link does not lose the rest. Downloads are size-capped and removed after ingestion.
    """
    job = ingest_urls.delay([str(u) for u in req.urls], asdict(req.to_ingest_options()))
    return http.success(
        JobAccepted(job_id=job.id, documents=[safe_filename(str(u)) for u in req.urls]),
        request,
        status_code=202,
    )


@app.delete("/documents", tags=["Documents"], summary="Remove documents from the index")
def delete_documents(req: DeleteDocumentsRequest, request: Request):
    """Drop the named documents' chunks. Fast enough to do inline — no job needed."""
    return http.success(remove_documents(req.documents), request)


@app.get(
    "/jobs/{job_id}",
    response_model=Envelope[JobStatus],
    tags=["Documents"],
    summary="Progress and result of a queued job",
)
def job_status(job_id: str, request: Request):
    """Poll this after a `202`. Results stay available for 24 hours."""
    if not re.fullmatch(r"[0-9a-fA-F-]{8,64}", job_id):
        raise HTTPException(422, "job_id is not a valid job identifier.")
    return http.success(_job_status(job_id), request)


@app.delete("/cache", tags=["System"], summary="Clear the shared query cache")
def clear_cache(request: Request):
    """Drop every cached answer. Rarely needed — a re-ingest invalidates entries on its own,
    because the index build time is part of the cache key."""
    return http.success({"cleared": cache.clear()}, request)


@app.get(
    "/models",
    tags=["System"],
    summary="LLM models available to the configured provider",
)
def models(request: Request):
    return http.success(list_models(), request)


@app.get("/health", tags=["System"], summary="Liveness + configuration")
def health(request: Request):
    return http.success(
        {
            "status": "ok",
            "vector_store": config.VECTOR_STORE,
            "llm_provider": config.LLM_PROVIDER,
            "llm_model": config.LLM_MODEL,
            "warm_up_s": request.app.state.warm_up_s,
            "embed_cache": embed_cache_info()._asdict(),
            "query_cache": cache.stats(),
        },
        request,
    )


async def _stage_upload(upload: UploadFile, name: str) -> Path:
    """Stream one upload to disk, refusing anything over the size limit.

    Streamed rather than read whole: `await upload.read()` on a large file is a memory spike a
    caller controls. The staged name is prefixed so two jobs uploading "report.pdf" cannot collide.
    """
    config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    path = config.UPLOAD_DIR / f"{uuid.uuid4().hex[:8]}_{name}"
    written = 0
    with path.open("wb") as f:
        while block := await upload.read(64 * 1024):
            written += len(block)
            if written > config.MAX_UPLOAD_BYTES:
                path.unlink(missing_ok=True)
                raise HTTPException(
                    413,
                    f"{name!r} exceeds the {config.MAX_UPLOAD_BYTES / 1e6:.0f} MB limit.",
                )
            f.write(block)
    if not written:
        path.unlink(missing_ok=True)
        raise HTTPException(422, f"{name!r} is empty.")
    return path


def _job_status(job_id: str) -> JobStatus:
    """Celery's states mapped to the four a client needs to act on."""
    result = AsyncResult(job_id, app=celery_app)
    state = result.state
    if state == "SUCCESS":
        return JobStatus(job_id=job_id, status="succeeded", result=result.result)
    if state == "FAILURE":
        # str(exception), never the traceback: the worker logged that against the job id
        return JobStatus(job_id=job_id, status="failed", error=str(result.result))
    if state in ("STARTED", "PROGRESS", "RETRY"):
        progress = result.info if isinstance(result.info, dict) else None
        return JobStatus(job_id=job_id, status="running", progress=progress)
    # PENDING also covers an unknown id: Celery cannot tell "queued" from "never existed"
    return JobStatus(job_id=job_id, status="queued")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--export-openapi":
        out = Path(sys.argv[2])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(app.openapi(), indent=2), encoding="utf-8")
        print(f"Wrote {out}")
    else:
        import uvicorn

        uvicorn.run(app, host="127.0.0.1", port=8000)
