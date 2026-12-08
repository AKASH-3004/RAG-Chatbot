"""HTTP response contract: one success envelope, one error envelope, and the handlers that enforce it.

Every endpoint returns the same shape, so a client writes one parser and one error path:

    success   {"ok": true,  "data": {...}, "meta": {"request_id": "...", "duration_ms": 12}}
    error     {"ok": false, "error": {"type": ..., "title": ..., "status": 404, "detail": ...,
                                      "request_id": "...", ...}}

The error body follows RFC 9457 (Problem Details) field names — `type`, `title`, `status`,
`detail`, `instance` — so the vocabulary is the standard one, wrapped in the same envelope as
success for a single client-side shape. `type` is a stable slug, not a prose message: clients
branch on it, humans read `detail`.

Two rules that matter more than the shape:
  - **Never leak internals.** An unexpected exception returns a generic message and a request id;
    the traceback goes to the log, where the id ties them together.
  - **Never lose the request id.** It is generated per request, returned in the body and the
    `X-Request-Id` header, and logged, so a user can quote it and the log can be found.
"""
import time
import uuid
from typing import Any

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from rag.logger import get_logger

log = get_logger("http")

REQUEST_ID_HEADER = "X-Request-Id"

# Stable, machine-readable error identifiers. Clients branch on these; the wording of `detail`
# may change at any time, these may not.
ERROR_TYPES = {
    400: "bad_request",
    401: "unauthorized",
    403: "forbidden",
    404: "not_found",
    409: "conflict",
    413: "payload_too_large",
    415: "unsupported_media_type",
    422: "validation_error",
    429: "rate_limited",
    500: "internal_error",
    502: "upstream_error",
    503: "service_unavailable",
    504: "upstream_timeout",
}

# Slugs that do not follow from a status code, passed to `error(..., error_type=...)`. Listed
# here because adding a `type` is an API change: this is the registry clients branch on.
# `rate_limited` above is *our* limit on a caller; these are the provider's limits on us, and a
# client treats them differently — `provider_quota_exhausted` will not clear by retrying soon.
PROVIDER_ERROR_TYPES = (
    "provider_rate_limited",      # 429, transient: wait out retry-after
    "provider_quota_exhausted",   # 429, not transient today: the budget is spent
    "provider_unauthorised",      # 503, needs an administrator
    "provider_timeout",           # 504
    "provider_unreachable",       # 503
    "provider_unavailable",       # 502, provider 5xx
    "provider_rejected",          # 502, provider 4xx
    "context_too_long",           # 413, the user can act: narrower question, fewer passages
    "provider_error",             # 502, anything unclassified
)


class Meta(BaseModel):
    request_id: str = Field(..., description="Correlates this response with the server logs.")
    duration_ms: int = Field(..., description="Server-side handling time.")


class Error(BaseModel):
    type: str = Field(..., description="Stable slug to branch on, e.g. 'validation_error'.",
                      examples=["validation_error"])
    title: str = Field(..., description="Short, human-readable summary of the problem class.")
    status: int = Field(..., description="HTTP status code, repeated for clients that only read the body.")
    detail: str = Field(..., description="What went wrong in this specific case.")
    request_id: str = Field(..., description="Quote this when reporting a problem.")
    errors: list[dict] | None = Field(None, description="Field-level problems, for validation failures.")


class ErrorResponse(BaseModel):
    """The body of every failed request."""
    ok: bool = Field(False, description="Always false here; success responses set it to true.")
    error: Error


def success(data: Any, request: Request, status_code: int = 200) -> JSONResponse:
    """Wrap a handler's result in the success envelope."""
    body = {"ok": True, "data": jsonable_encoder(data), "meta": _meta(request)}
    return JSONResponse(status_code=status_code, content=body, headers=_headers(request))


def error(request: Request, status: int, detail: str, *, title: str | None = None,
          errors: list[dict] | None = None, headers: dict | None = None,
          error_type: str | None = None) -> JSONResponse:
    """Wrap a failure in the error envelope.

    `error_type` overrides the slug the status would imply, for when one status covers several
    distinct causes a client should branch on differently — a 429 is this caller's own limit or
    the provider's, and only one of the two is worth retrying soon.
    """
    body = {
        "ok": False,
        "error": {
            "type": error_type or ERROR_TYPES.get(status, "error"),
            "title": title or ERROR_TYPES.get(status, "Error").replace("_", " ").capitalize(),
            "status": status,
            "detail": detail,
            "request_id": _request_id(request),
            **({"errors": errors} if errors else {}),
        },
    }
    return JSONResponse(status_code=status, content=body, headers={**_headers(request), **(headers or {})})


def _request_id(request: Request) -> str:
    # Honour an upstream id (load balancer, gateway) so one id follows a request across services
    if not getattr(request.state, "request_id", None):
        request.state.request_id = request.headers.get(REQUEST_ID_HEADER) or uuid.uuid4().hex[:16]
    return request.state.request_id


def _meta(request: Request) -> dict:
    started = getattr(request.state, "started_at", None)
    return {"request_id": _request_id(request),
            "duration_ms": int((time.perf_counter() - started) * 1000) if started else 0}


def _headers(request: Request) -> dict:
    return {REQUEST_ID_HEADER: _request_id(request)}


# Headers every response carries. These instruct the *browser*, which is their whole scope and
# their whole limit: none of them affects curl, a Python client or anything else without a
# rendering engine. They are not a substitute for authentication, and nothing here encrypts
# anything — encryption is TLS, a layer below. HSTS only tells a browser to insist on it.
SECURITY_HEADERS = {
    # The API returns JSON, never a document to render. nosniff stops a browser from deciding
    # otherwise and executing a response that an attacker arranged to look like script.
    "X-Content-Type-Options": "nosniff",
    # No endpoint here is meant to be framed, so clickjacking has no surface. `frame-ancestors`
    # in the CSP is the modern form; X-Frame-Options stays for browsers that predate it.
    "X-Frame-Options": "DENY",
    # A JSON API needs none of script, style, image or frame, so the strictest policy that can
    # be written is also the correct one. It costs nothing because nothing here renders.
    "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'; base-uri 'none'",
    # Do not leak the full URL (which can carry a session id or a user id) to another origin.
    "Referrer-Policy": "no-referrer",
    # This API needs no device capability; deny them rather than enumerate them.
    "Permissions-Policy": "geolocation=(), microphone=(), camera=()",
}

# HSTS is sent only over HTTPS. On plain HTTP it does nothing but, if a browser ever did honour
# it from a dev server on localhost, it would pin the whole host to HTTPS and break it — a
# header that can brick local development is worth gating rather than setting unconditionally.
HSTS_HEADER = "max-age=31536000; includeSubDomains"


def install(app: FastAPI, *, unexpected_handlers: dict[type, int] | None = None,
            cors_origins: list[str] | None = None, security_headers: bool = True) -> None:
    """Give an app the envelope: request ids, timing, and every failure in the same shape.

    `unexpected_handlers` maps an exception class to the status it should become — used for
    domain errors the app raises (a ValueError for an unknown setting is a 400, not a 500).

    `cors_origins` is an allow-list of browser origins. It is a list, never `["*"]` with
    credentials: a wildcard tells every website on the internet that its JavaScript may call this
    API with the user's browser. Empty means no CORS headers at all, which is the right default
    for an API with no browser client — a same-origin UI needs none.

    `security_headers` adds the browser-directed headers above. Both of these constrain browsers
    only; neither authenticates anybody.
    """
    if cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cors_origins,
            # Credentials are off: there is no cookie or auth header to carry yet, and turning
            # them on with a loose origin list is how a CSRF hole is built.
            allow_credentials=False,
            allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
            # Named rather than "*", so a new header is a deliberate decision.
            allow_headers=["Content-Type", "X-Request-Id", "X-Device-Id"],
            # Without this a browser cannot read them, so a client could not show a user their
            # own rate-limit budget or quote a request id in a bug report.
            expose_headers=[REQUEST_ID_HEADER, "RateLimit-Limit", "RateLimit-Remaining",
                            "RateLimit-Reset", "Retry-After"],
            max_age=600,
        )

    @app.middleware("http")
    async def _tag_and_time(request: Request, call_next):
        request.state.started_at = time.perf_counter()
        _request_id(request)
        response = await call_next(request)
        response.headers[REQUEST_ID_HEADER] = request.state.request_id
        if security_headers:
            # setdefault, not assignment: a route that deliberately set one of these keeps it.
            for name, value in SECURITY_HEADERS.items():
                response.headers.setdefault(name, value)
            if request.url.scheme == "https":
                response.headers.setdefault("Strict-Transport-Security", HSTS_HEADER)
        return response

    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, exc: RequestValidationError):
        # Report every bad field at once: fixing them one round trip at a time is miserable
        errors = [{"field": ".".join(str(p) for p in e["loc"][1:]) or "body",
                   "message": e["msg"], "type": e["type"]} for e in exc.errors()]
        return error(request, 422, f"{len(errors)} field(s) failed validation.",
                     title="Request validation failed", errors=errors)

    @app.exception_handler(StarletteHTTPException)
    async def _http(request: Request, exc: StarletteHTTPException):
        detail = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
        return error(request, exc.status_code, detail, headers=dict(exc.headers or {}))

    for exc_class, status in (unexpected_handlers or {}).items():
        app.add_exception_handler(exc_class, _domain_handler(status))

    @app.exception_handler(Exception)
    async def _unexpected(request: Request, exc: Exception):
        # The only place a traceback is produced, and the only place it stays: the client gets a
        # generic message plus the id that finds this log line.
        request_id = _request_id(request)
        log.exception("unhandled | request_id=%s | %s %s", request_id, request.method, request.url.path)
        return error(request, 500, "The server could not complete this request. "
                                   f"Quote request id {request_id} when reporting it.")


def _domain_handler(status: int):
    async def handler(request: Request, exc: Exception) -> JSONResponse:
        # Domain errors carry a message written for the caller, so it is safe to pass through
        log.info("domain error | %s | %s", type(exc).__name__, exc)
        return error(request, status, str(exc))
    return handler
