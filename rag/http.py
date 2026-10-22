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
          errors: list[dict] | None = None, headers: dict | None = None) -> JSONResponse:
    """Wrap a failure in the error envelope."""
    body = {
        "ok": False,
        "error": {
            "type": ERROR_TYPES.get(status, "error"),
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


def install(app: FastAPI, *, unexpected_handlers: dict[type, int] | None = None) -> None:
    """Give an app the envelope: request ids, timing, and every failure in the same shape.

    `unexpected_handlers` maps an exception class to the status it should become — used for
    domain errors the app raises (a ValueError for an unknown setting is a 400, not a 500).
    """
    @app.middleware("http")
    async def _tag_and_time(request: Request, call_next):
        request.state.started_at = time.perf_counter()
        _request_id(request)
        response = await call_next(request)
        response.headers[REQUEST_ID_HEADER] = request.state.request_id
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
