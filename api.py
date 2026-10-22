"""HTTP API for the RAG pipeline. Swagger UI: http://localhost:8000/docs · ReDoc: /redoc

  .venv/bin/uvicorn api:app --reload                     # run (dev)
  .venv/bin/python api.py --export-openapi docs/openapi.json   # write the OpenAPI spec to a file

Request settings are generated from RagSettings, so the API, the UI and the evals share one
definition (and its field docs become the Swagger descriptions).
"""
import json
import sys
from contextlib import asynccontextmanager
from dataclasses import asdict, fields
from pathlib import Path

from fastapi import FastAPI, Request
from pydantic import BaseModel, Field, create_model

from rag import cache, config, http
from rag.chunking import STRATEGIES
from rag.embedder import embed_cache_info
from rag.http import ErrorResponse, Meta
from rag.ingest import IngestOptions, build_index
from rag.llm import APIStatusError, list_models
from rag.loaders import IMAGE_MODES
from rag.pipeline import RagResult, answer, warm_up
from rag.settings import RagSettings
from rag.store import index_stats

# ---------------- Models (these are the Swagger schemas) ----------------

# Every RagSettings field, optional: omitted fields keep the server defaults from rag/config.py.
# Fields that are nullable in RagSettings (reranker, system_prompt) accept an explicit null.
SettingsOverride = create_model(
    "SettingsOverride",
    **{f.name: (f.type | None, Field(None, description=f.metadata.get("doc"))) for f in fields(RagSettings)},
)


class Envelope[DataT](BaseModel):
    """Every successful response. Failures use the same `ok` flag with an `error` object instead
    (see `rag/http.py`), so a client parses one shape either way."""
    ok: bool = Field(True, description="Always true here; failures set it to false.")
    data: DataT
    meta: Meta


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="The user's question.",
                          examples=["Does the spread operator create a deep copy?"])
    settings: SettingsOverride | None = Field(None, description="Optional per-request overrides.")


class ChunkOut(BaseModel):
    chunk_id: str = Field(..., description="'<source>::<n>'; merged passages join ids with '+'.")
    source: str = Field(..., description="Document the chunk came from.")
    score: float = Field(..., description="Reranker score, RRF score or similarity, depending on settings.")
    ranks: dict = Field(..., description="Where each stage ranked it, e.g. {'dense': 2, 'lexical': 1, 'rerank': 1}.")
    text: str = Field(..., description="The text the LLM received.")


class AskResponse(BaseModel):
    answer: str | None = Field(..., description="LLM answer; null for /retrieve.")
    route: str = Field("retrieval", description="'retrieval' (documents) or 'sql' (spreadsheet aggregation).")
    semantic_match: dict = Field(default_factory=dict,
                                 description="Set when a similar question's cached answer was reused: "
                                             "{'question': ..., 'similarity': ...}.")
    sql: dict = Field(default_factory=dict, description="SQL route only: {'query': ..., 'rows': [...]}.")
    citations: dict = Field(..., description="{'cited': [chunk_id...], 'invalid': [n...]} parsed from [n] markers.")
    chunks: list[ChunkOut] = Field(..., description="Passages sent to the LLM, best first.")
    timings_s: dict = Field(..., description="Seconds per stage: embed, dense, lexical, rerank, "
                                              "context, generation, total.")
    usage: dict = Field(..., description="LLM token usage.")
    settings: dict = Field(..., description="Effective settings after applying overrides.")


class IngestRequest(BaseModel):
    chunking: str = Field(config.CHUNKING, description=f"One of {list(STRATEGIES)}.")
    max_tokens: int = Field(config.CHUNK_MAX_TOKENS, description="structure/parent_child: tokens per chunk (parent).")
    child_tokens: int = Field(config.CHILD_MAX_TOKENS, description="parent_child: tokens per child.")
    headers: bool = Field(config.CHUNK_HEADERS, description="Prepend 'Section: Doc > Heading' to chunks.")
    size: int = Field(config.CHUNK_SIZE_WORDS, description="fixed_words: words per chunk.")
    overlap: int = Field(config.CHUNK_OVERLAP_WORDS, description="fixed_words: overlapping words.")
    images: str = Field(config.IMAGE_MODE, description=f"Images in PDF/DOCX, one of {list(IMAGE_MODES)}: "
                        "none = drop, ocr = text in images (Tesseract), vision = + VISION_MODEL description.")


# ---------------- App ----------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load models / connect before serving, so the first request isn't slow
    app.state.warm_up_s = warm_up()
    yield


# Documented once and attached to every route, so the error contract appears in Swagger next to
# each endpoint rather than only in prose.
ERROR_RESPONSES = {
    400: {"model": ErrorResponse, "description": "Invalid setting or unsupported value."},
    422: {"model": ErrorResponse, "description": "Request body failed validation; `errors` lists each field."},
    429: {"model": ErrorResponse, "description": "The LLM provider rate-limited this request; see `retry-after`."},
    500: {"model": ErrorResponse, "description": "Unexpected failure; quote `request_id` when reporting it."},
    503: {"model": ErrorResponse, "description": "A dependency (vector store, LLM provider) is unavailable."},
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
http.install(app, unexpected_handlers={ValueError: 400})


@app.exception_handler(APIStatusError)
async def upstream_error(request: Request, exc: APIStatusError):
    """Pass the LLM provider's status through (429 rate limit, 503 overloaded) rather than a flat
    500, so clients back off on the right signal instead of retrying immediately."""
    retry_after = exc.response.headers.get("retry-after")
    return http.error(request, exc.status_code, f"The language model provider returned an error: {exc.message}",
                      title="Upstream provider error",
                      headers={"retry-after": retry_after} if retry_after else None)


def _run(req: AskRequest, generate: bool) -> AskResponse:
    # exclude_unset (not exclude_none): an explicit null must reach the pipeline, e.g. {"reranker": null} = off
    overrides = req.settings.model_dump(exclude_unset=True) if req.settings else {}
    result: RagResult = answer(req.question, RagSettings(**overrides), generate_answer=generate)
    return AskResponse(
        answer=result.answer,
        route=result.route,
        semantic_match=result.semantic_match,
        sql=result.sql,
        citations=result.citations,
        chunks=[ChunkOut(chunk_id=c.chunk_id, source=c.source, score=c.score, ranks=c.ranks, text=c.text)
                for c in result.chunks],
        timings_s=result.timings_s,
        usage=result.usage,
        settings=asdict(result.settings),
    )


@app.post("/ask", response_model=Envelope[AskResponse], tags=["RAG"], summary="Answer a question (full RAG)")
def ask(req: AskRequest, request: Request):
    """Retrieve → rerank → assemble context → grounded LLM answer with `[n]` citations."""
    return http.success(_run(req, generate=True), request)


@app.post("/retrieve", response_model=Envelope[AskResponse], tags=["RAG"],
          summary="Retrieval only (no LLM call)")
def retrieve(req: AskRequest, request: Request):
    """Same pipeline without generation — see which chunks would be sent, at zero token cost."""
    return http.success(_run(req, generate=False), request)


@app.get("/index", tags=["Index"], summary="Current index stats")
def get_index(request: Request):
    """Doc/chunk counts and how the index was built (chunking, tokens per chunk, built_at…)."""
    return http.success(index_stats(), request)


@app.post("/ingest", tags=["Index"], summary="Rebuild the index from data/raw")
def ingest(req: IngestRequest, request: Request):
    """Convert (PDF/DOCX/MD/TXT → Markdown), re-chunk and re-embed every document in `data/raw/`.
    **Replaces the whole index** for all users."""
    stats = build_index(IngestOptions(chunking=req.chunking, image_mode=req.images, size=req.size,
                                      overlap=req.overlap, max_tokens=req.max_tokens,
                                      child_tokens=req.child_tokens, headers=req.headers))
    return http.success(stats, request)


@app.delete("/cache", tags=["System"], summary="Clear the shared query cache")
def clear_cache(request: Request):
    """Drop every cached answer. Rarely needed — a re-ingest invalidates entries on its own,
    because the index build time is part of the cache key."""
    return http.success({"cleared": cache.clear()}, request)


@app.get("/models", tags=["System"], summary="LLM models available to the configured provider")
def models(request: Request):
    return http.success(list_models(), request)


@app.get("/health", tags=["System"], summary="Liveness + configuration")
def health(request: Request):
    return http.success({
        "status": "ok",
        "vector_store": config.VECTOR_STORE,
        "llm_provider": config.LLM_PROVIDER,
        "llm_model": config.LLM_MODEL,
        "warm_up_s": request.app.state.warm_up_s,
        "embed_cache": embed_cache_info()._asdict(),
        "query_cache": cache.stats(),
    }, request)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--export-openapi":
        out = Path(sys.argv[2])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(app.openapi(), indent=2), encoding="utf-8")
        print(f"Wrote {out}")
    else:
        import uvicorn
        uvicorn.run(app, host="127.0.0.1", port=8000)
