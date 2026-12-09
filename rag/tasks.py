"""Background work: Celery tasks for anything too slow to run inside a request.

Two kinds, for the same reason (CLAUDE.md: long work does not belong in a request):

*Ingestion*, on demand. Converting, OCR or a vision call per image, then embedding — seconds of
work. The API accepts the upload, returns `202` with a job id, and one of these tasks does it; the
client polls `/jobs/{id}`.

*The memory sweep*, on a schedule. Fact extraction and the conversation summary fold are both LLM
calls that nobody is waiting on, and neither has a request to hang off: a conversation ends by
*going quiet*, which is not an HTTP event. So a beat task looks for the quiet ones (see
`beat_schedule` below).

Running the pipeline in a worker also keeps the API process free of the models: the worker loads
the embedder once at startup (see `warm_worker`) and reuses it for every job.
"""
import ipaddress
import socket
import tempfile
from pathlib import Path
from urllib.parse import unquote, urlparse

import httpx
from celery import Celery
from celery.signals import worker_ready

from rag import config
from rag.ingest import IngestOptions, _readable_formats, add_documents, build_index
from rag.loaders import SUPPORTED
from rag.logger import capture_library_logs, get_logger

log = get_logger("tasks")
# Celery logs through stdlib logging to its own handlers, so without this a worker's output only
# exists on the console — lost under systemd or in a container. Captured at import so it covers
# startup, not just what happens once a task runs.
capture_library_logs("celery", category_as="celery")

celery_app = Celery("rag", broker=config.CELERY_BROKER_URL, backend=config.CELERY_RESULT_BACKEND)
celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],          # never unpickle: a broker message is untrusted input
    result_expires=config.JOB_RESULT_TTL_S,
    task_track_started=True,          # so a client can tell "queued" from "running"
    task_acks_late=True,              # a crashed worker returns the job to the queue
    worker_prefetch_multiplier=1,     # long tasks: don't let one worker hoard the queue
    task_time_limit=config.JOB_TIME_LIMIT_S,
    task_soft_time_limit=config.JOB_TIME_LIMIT_S - 30,
    # Celery reconfigures the root logger on startup, which would replace the handlers that write
    # to logs/<day>/celery.log. Keep ours.
    worker_hijack_root_logger=False,
    # Celery also pipes the worker's stdout into a logger, which turns every progress-bar frame
    # from sentence-transformers into a log line — measured at 44% of the file on one boot.
    # Anything worth keeping already goes through rag.logger.
    worker_redirect_stdouts=False,
)

# The schedule lives beside the task it runs, so there is one place to read "what happens
# unprompted". It needs `celery -A rag.tasks beat` alongside the worker; without beat the sweep
# simply never fires, and memory keeps working — the verbatim window bounds every prompt on its
# own, so an unrun fold costs compression and an unrun extraction costs personalisation, not
# correctness.
celery_app.conf.beat_schedule = {
    "memory-sweep": {
        "task": "rag.memory_sweep",
        "schedule": float(config.MEMORY_SWEEP_INTERVAL_S),
        # A sweep that is already running must not be queued again behind itself: with a 5-minute
        # schedule and a batch of LLM calls, a slow provider would otherwise build a backlog of
        # identical tasks all claiming nothing.
        "options": {"expires": float(config.MEMORY_SWEEP_INTERVAL_S)},
    },
}


@worker_ready.connect
def warm_worker(**_):
    """Load the models once per worker, not once per job."""
    from rag.pipeline import warm_up

    log.info("worker | warm-up | %s", warm_up())


@celery_app.task(name="rag.memory_sweep")
def memory_sweep() -> dict:
    """Extract facts from conversations that have gone quiet, and fold their summaries.

    Both halves are the same shape — claim rows, do an LLM call per row — and both are keyed on the
    same partial index (`conversations_pending_idx`), so they share one task rather than two beat
    entries competing for the same workers.

    One session's failure never stops the sweep: `memory.extract_facts` and `memory.fold_summary`
    each swallow their own errors and mark the row done, so this loop sees a count, not an
    exception. What it does catch is the claim itself failing — a sweep with no database has
    nothing to report and must not crash a worker that is also serving ingestion.
    """
    from rag import memory

    stats = {"sessions": 0, "facts": 0, "summaries": 0}
    try:
        claimed = memory.claim_for_extraction()
        pending = memory.claim_for_summary()
    except Exception as e:
        log.warning("memory sweep | could not claim | %s: %s", type(e).__name__, e)
        return stats

    # `config.LLM_MODEL`, not a knob of its own: a worker has no caller's RagSettings, and the
    # rewriter already uses the configured chat model rather than a second one. Two more model
    # knobs would be two more things to keep in step with .env for no measured gain.
    for session_id, user_id in claimed:
        stats["sessions"] += 1
        stats["facts"] += memory.extract_facts(session_id, user_id, config.LLM_MODEL)
    for session_id in pending:
        stats["summaries"] += int(memory.fold_summary(session_id, config.LLM_MODEL))

    # Pruning rides along: it is the third thing that has to happen on a timer and has no request
    # to hang off, and it is a single DELETE rather than a batch of LLM calls.
    stats["pruned"] = memory.prune_expired()
    if any(stats.values()):
        log.info("memory sweep", **stats)
    return stats


# A full rebuild replaces the index for *everyone*, so two running at once would race on the same
# store. This Redis lock makes a second attempt report "already running" instead of corrupting the
# first; it is a courtesy, not the correctness guarantee — Celery with one worker already serialises
# — so if Redis is unreachable the rebuild still runs (fail-open), it just loses the clean message.
_REBUILD_LOCK_KEY = "rag:rebuild:lock"


class RebuildInProgress(Exception):
    """Raised when a rebuild is asked for while one is already running."""


@celery_app.task(bind=True, name="rag.rebuild_index")
def rebuild_index(self, options: dict | None = None) -> dict:
    """Re-chunk and re-embed every document in data/raw, replacing the whole index.

    Runs in a worker, not a request: a rebuild is minutes of work (convert, OCR, embed per
    document), far longer than an HTTP request should live. The API returns 202 + a job id and the
    client polls /jobs/{id}.
    """
    lock = _acquire_rebuild_lock()
    try:
        self.update_state(state="PROGRESS", meta={"stage": "rebuilding"})
        return build_index(_options(options))
    finally:
        _release_rebuild_lock(lock)


def _acquire_rebuild_lock() -> str | None:
    """Claim the rebuild lock, or raise RebuildInProgress. Returns a token to release it with."""
    import uuid

    from rag import cache

    client = cache._client()
    if client is None:  # no Redis: cannot coordinate, so let the rebuild proceed
        return None
    token = uuid.uuid4().hex
    # NX so only the first setter wins; EX so a worker that dies mid-rebuild cannot wedge the lock.
    if not client.set(_REBUILD_LOCK_KEY, token, nx=True, ex=config.JOB_TIME_LIMIT_S):
        raise RebuildInProgress("A full index rebuild is already running. Wait for it to finish, "
                                "then check /index for the result.")
    return token


def _release_rebuild_lock(token: str | None) -> None:
    """Release the lock, but only if we still hold it (never free a lock a later rebuild took)."""
    if token is None:
        return
    from rag import cache

    client = cache._client()
    if client is None:
        return
    # Compare-and-delete so a rebuild that overran its lock TTL cannot delete the next one's lock.
    try:
        if client.get(_REBUILD_LOCK_KEY) == token:
            client.delete(_REBUILD_LOCK_KEY)
    except Exception as e:  # releasing is best-effort; the TTL is the backstop
        log.warning("rebuild lock release failed | %s: %s", type(e).__name__, e)



@celery_app.task(bind=True, name="rag.ingest_paths")
def ingest_paths(self, paths: list[str], options: dict | None = None, delete_after: bool | None = None,
                 names: list[str] | None = None) -> dict:
    """Ingest files already on disk (an upload the API has saved).

    `names` are the filenames the user uploaded; the paths are staged under collision-proof names
    that should not leak into search results.
    """
    self.update_state(state="PROGRESS", meta={"stage": "ingesting", "documents": len(paths)})
    return add_documents([Path(p) for p in paths], _options(options),
                         config.DELETE_AFTER_INGEST if delete_after is None else delete_after, names)


@celery_app.task(bind=True, name="rag.ingest_urls")
def ingest_urls(self, urls: list[str], options: dict | None = None) -> dict:
    """Download documents, then ingest them.

    Downloads land in a temporary directory that is removed whichever way the task ends, so a
    failed download never leaves files behind — the "delete after ingest" rule applies to a bulk
    URL job by construction.
    """
    results = {"downloaded": [], "failed": []}
    with tempfile.TemporaryDirectory(prefix="rag-urls-") as tmp:
        with httpx.Client(follow_redirects=False, timeout=config.DOWNLOAD_TIMEOUT_S) as client:
            for i, url in enumerate(urls, 1):
                self.update_state(state="PROGRESS", meta={"stage": "downloading", "done": i - 1, "total": len(urls)})
                try:
                    results["downloaded"].append(str(_download(client, url, Path(tmp))))
                except Exception as e:
                    # One bad URL must not lose a whole batch: record it and keep going
                    log.warning("download failed | %s | %s: %s", url, type(e).__name__, e)
                    results["failed"].append({"url": url, "error": f"{type(e).__name__}: {e}"})

        if not results["downloaded"]:
            raise ValueError(f"None of the {len(urls)} links could be downloaded. "
                         "Check that each one is reachable and points directly at a file.")
        self.update_state(state="PROGRESS", meta={"stage": "ingesting", "documents": len(results["downloaded"])})
        # delete_after is irrelevant here: the temporary directory goes either way
        stats = add_documents([Path(p) for p in results["downloaded"]], _options(options), delete_after=False)
        stats = {k: v for k, v in stats.items() if k != "deleted_source_files"}

    return {**stats, "failed_urls": results["failed"]}


def _options(options: dict | None) -> IngestOptions:
    """Rebuild IngestOptions from the JSON a task was given, ignoring unknown keys."""
    fields = IngestOptions.__dataclass_fields__
    return IngestOptions(**{k: v for k, v in (options or {}).items() if k in fields})


def _ensure_public_host(host: str) -> list[str]:
    """Resolve `host` and refuse it if any address it maps to is not a public one.

    A bulk-URL job fetches a host the *caller* chose, which is the classic SSRF setup: a link to
    `http://169.254.169.254/...` or `http://10.0.0.5/...` would make the worker read our own cloud
    metadata or an internal service. DNS is resolved once here, every address it returns is
    checked, and the vetted addresses are returned so the actual connection can be pinned to one of
    them — if we resolved again at connect time, a name that answered "public" now and "private" a
    moment later (DNS rebinding) would slip through.

    Returns the vetted IP strings. Raises ValueError naming the host (never the private address, so
    the error cannot be used to map the internal network) when any resolved address is off-limits.
    """
    if not config.BLOCK_PRIVATE_DOWNLOAD_HOSTS:
        return []
    if not host:
        raise ValueError("This link has no host to fetch from.")
    try:
        # getaddrinfo, not gethostbyname: it also covers IPv6 and every A/AAAA record a name has,
        # so a name with one public and one private address cannot pass on the public one alone.
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as e:
        raise ValueError(f"This link's host ({host}) could not be resolved.") from e
    addresses = {info[4][0] for info in infos}
    for addr in addresses:
        ip = ipaddress.ip_address(addr.split("%")[0])  # strip any IPv6 zone id
        if not ip.is_global or ip.is_multicast:
            raise ValueError(f"This link points inside a private network ({host}), which is not "
                             "allowed. Link to a publicly reachable file instead.")
    return sorted(addresses)


def _download(client, url: str, into: Path) -> Path:
    """Fetch one URL into `into`, refusing anything the pipeline could not ingest anyway.

    Three guards, each against a different claim the request makes about itself:
      - *where* it points — every host in the redirect chain is resolved and refused if it lands on
        a private, loopback, link-local or metadata address (SSRF); the connection is pinned to the
        IP that was vetted, so a name cannot resolve public here and private at connect time.
      - *what* it is — the extension must be one the pipeline can actually ingest.
      - *how big* it is — checked twice, the advertised Content-Length and then the bytes that
        actually arrive, because the header is a claim, not a guarantee.

    Redirects are followed by hand (the client is created with follow_redirects=False) so each hop
    can be validated before it is fetched: a public URL that 302s to the metadata endpoint is the
    standard way to defeat a check that only looks at the first URL.
    """
    current = url
    for _ in range(config.MAX_DOWNLOAD_REDIRECTS + 1):
        request_url, request_kwargs = _pinned_request(current)

        with client.stream("GET", request_url, **request_kwargs) as response:
            if response.is_redirect:
                location = response.headers.get("location")
                if not location:
                    raise ValueError("This link redirects without saying where to.")
                # Resolve the redirect against the *logical* url (host), not the pinned IP url, so a
                # relative Location keeps pointing at the host the hop was about.
                current = str(httpx.URL(current).join(location))
                response.close()
                continue
            response.raise_for_status()
            return _stream_to_disk(response, url, into)

    raise ValueError(f"This link redirects more than {config.MAX_DOWNLOAD_REDIRECTS} times, "
                     "which is almost always a loop. Link directly to the file.")


def _pinned_request(url: str) -> tuple[str, dict]:
    """Turn a logical url into a request that connects to a vetted IP, never re-resolving the name.

    Validation (`_ensure_public_host`) and connection must use the *same* address or a name that
    answers public-then-private defeats the check. So the url handed to httpx has its host replaced
    by one vetted IP, while the Host header and TLS SNI keep the original name — the server still
    sees the request it expects, but the socket can only reach the address we approved.
    """
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"This link uses an unsupported scheme ({parsed.scheme or 'none'}); "
                         "only http and https links can be fetched.")
    host = parsed.hostname or ""
    vetted = _ensure_public_host(host)
    if not vetted:  # guarding disabled — fetch by name as given
        return url, {}

    pinned = httpx.URL(url).copy_with(host=vetted[0])
    return str(pinned), {
        "headers": {"Host": parsed.netloc},
        "extensions": {"sni_hostname": host},
    }


def _stream_to_disk(response, url: str, into: Path) -> Path:
    """Write a validated response to disk, enforcing the file-type and size limits as bytes arrive."""
    declared = int(response.headers.get("content-length") or 0)
    if declared > config.MAX_UPLOAD_BYTES:
        raise ValueError(f"This file is {declared / 1e6:.1f} MB, over the "
                         f"{config.MAX_UPLOAD_BYTES / 1e6:.0f} MB limit per file.")

    # The name comes from the *original* url the caller gave, not the post-redirect url: that is the
    # identity the user will recognise, and redirects must not rename the document behind their back.
    path = into / safe_filename(url)
    if path.suffix.lower() not in SUPPORTED:
        raise ValueError(f"This link points at a {path.suffix or 'unknown'} file, which is not supported. "
                         f"Please link to {_readable_formats()}.")

    written = 0
    with path.open("wb") as f:
        for block in response.iter_bytes(chunk_size=64 * 1024):
            written += len(block)
            if written > config.MAX_UPLOAD_BYTES:
                raise ValueError("The download stopped because the file is over the "
                                 f"{config.MAX_UPLOAD_BYTES / 1e6:.0f} MB limit per file.")
            f.write(block)
    if not written:
        raise ValueError("The downloaded file is empty — the link may be broken or require sign-in.")
    return path


def safe_filename(url: str) -> str:
    """A filename derived from a URL that cannot escape its directory.

    The name becomes the document's `source`, so it is user-visible and must stay harmless:
    path separators, parent references and leading dots are all removed rather than escaped.
    """
    name = Path(unquote(urlparse(url).path)).name
    name = name.replace("\\", "_").replace("/", "_").lstrip(".").strip() or "document"
    return name[:120]
