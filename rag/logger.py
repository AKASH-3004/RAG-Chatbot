"""Structured logging: one directory per day, one file per concern.

    logs/2026-10-27/app.log       pipeline, http, ingest, loaders, evals, sheets.{sql,etl}
    logs/2026-10-27/db.log        store, cache, sheets.store — anything talking to Postgres/Redis
    logs/2026-10-27/celery.log    the ingestion workers
    logs/2026-10-27/queries.jsonl one trace per query (unchanged shape)

Every line is a JSON object (structlog's JSONRenderer), so the files can be shipped to Loki,
Datadog or ELK without a parser. `grep` still works on them because the keys are stable;
`COMMANDS.md §8` has the jq recipes for reading them by eye.

A day's directory is created on first write, and directories older than LOG_RETENTION_DAYS are
removed then too — the alternative is a `logs/` that grows without limit on a dev machine.

Everything written here is redacted first (see `redact`). A question is the one field a user
controls completely, and a trace outlives the query that made it — measured before this existed:
a card number and an email address reached the logs in plaintext.
"""
import json
import logging
import re
import shutil
from datetime import date, datetime
from pathlib import Path

import structlog

from rag import config

LOG_DIR = config.ROOT / "logs"
LOG_RETENTION_DAYS = 30

# Which file a logger writes to. A logger not listed here goes to app.log, so a new module logs
# somewhere sensible without having to be registered. Prefixes match a logger and its children,
# which is how a library's whole tree ("celery.worker", "celery.app.trace") lands in one file.
_CATEGORIES: dict[str, str] = {
    "store": "db", "cache": "db", "sheets.store": "db", "memory": "db",
    "tasks": "celery", "celery": "celery",
}


def log_dir(day: date | None = None) -> Path:
    """The directory for a given day, created on demand."""
    path = LOG_DIR / (day or date.today()).isoformat()
    path.mkdir(parents=True, exist_ok=True)
    return path


def category(name: str) -> str:
    """Which log file a logger name belongs in. Longest prefix wins, so a child goes where its
    parent does unless it is registered more specifically."""
    for prefix in sorted(_CATEGORIES, key=len, reverse=True):
        if name == prefix or name.startswith(f"{prefix}."):
            return _CATEGORIES[prefix]
    return "app"


def log_file(name: str, day: date | None = None) -> Path:
    """Where this logger's lines land today."""
    return log_dir(day) / f"{category(name)}.log"


def query_log(day: date | None = None) -> Path:
    return log_dir(day) / "queries.jsonl"


def prune_old_logs(keep_days: int = LOG_RETENTION_DAYS, today: date | None = None) -> list[str]:
    """Delete day directories older than `keep_days`. Returns the names removed.

    Only directories whose name is an ISO date are considered, so nothing else in `logs/` is ever
    touched — the old `rag.log` and `queries.jsonl` from before this layout are left alone.
    """
    if not LOG_DIR.exists():
        return []
    cutoff = (today or date.today()).toordinal() - keep_days
    removed = []
    for entry in LOG_DIR.iterdir():
        if not entry.is_dir():
            continue
        try:
            day = date.fromisoformat(entry.name)
        except ValueError:
            continue              # not a day directory; not ours to delete
        if day.toordinal() < cutoff:
            shutil.rmtree(entry, ignore_errors=True)
            removed.append(entry.name)
    return removed

# Patterns ordered longest-match-first: an email contains no card number, but a card number can
# sit inside a longer digit run, so the card rule runs before the generic long-number rule.
_PII_PATTERNS = (
    ("EMAIL", re.compile(r"\b[\w.%+-]+@[\w.-]+\.[A-Za-z]{2,}\b")),
    # 13-19 digits, optionally spaced or hyphenated in groups — validated by Luhn below
    ("CARD", re.compile(r"\b(?:\d[ -]?){12,18}\d\b")),
    # E.164 and common national forms: an optional +country code, then 2-3 groups of digits
    # separated by spaces, hyphens or brackets. Requires either a leading + or at least one
    # separator, so a bare run of digits (an order id, a token count) is not taken for a phone
    # number; requires 9+ digits in total, so a date or a short code is not either.
    # `(?![:\d])` stops the match running into a clock time: without it `2026-10-23 17:40:35`
    # matched as far as "2026-10-23 17", which is neither a date nor a phone number.
    ("PHONE", re.compile(r"\+?\d{1,4}(?:[ -]\(?\d{2,5}\)?){1,3}\d{0,5}\b(?![:\d])")),
    # Provider credentials. A provider's own error text can quote the key it rejected
    # ("Incorrect API key provided: gsk_live_..."), and that text is logged by the upstream
    # handler — so a bad key ends up in a file that outlives the incident. Matched by the
    # issuer prefixes the OpenAI-compatible providers actually use, plus the JWT shape, rather
    # than by "any long token": a chunk id and a request id are long tokens too.
    ("SECRET", re.compile(r"\b(?:sk|gsk|pk|rk|xoxb|ghp|gho|AKIA)[-_][A-Za-z0-9_-]{8,}\b")),
    ("TOKEN", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+")),
)
# A log is full of dates and times, and `2026-10-23` matches the phone shape exactly. Checked
# before redacting rather than written into the pattern, because the pattern is already doing
# enough work and this reads as what it is: not a phone number.
# Anchored at the start only, not the end: a hit that *begins* with a date is a date followed by
# something else, never a phone number.
_NOT_A_PHONE = re.compile(r"""
      ^\d{4}-\d{1,2}-\d{1,2}\b     # ISO date
    | ^\d{1,2}-\d{1,2}-\d{4}\b     # day-first or month-first date
    | ^\d{1,2}:\d{2}               # clock time
""", re.X)


def _luhn_ok(digits: str) -> bool:
    """The checksum every real card number satisfies.

    Without it the card rule would redact any 13-19 digit run — an order id, a chunk count, a
    timestamp — and a log full of [CARD] is as useless as one full of card numbers.
    """
    total, parity = 0, len(digits) % 2
    for i, ch in enumerate(digits):
        d = int(ch)
        if i % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def redact(text: str) -> str:
    """Replace personal data with a label, keeping the text readable for debugging.

    Deliberately pattern-based and local: a cloud PII service would send every question to a
    third party, which is the opposite of the goal, and a model would add latency to the logging
    path. The trade-off is recall — this catches the common identifiers, not names or addresses —
    so it reduces exposure rather than guaranteeing a clean log.
    """
    if not text:
        return text
    for label, pattern in _PII_PATTERNS:
        def replace(m, label=label):
            hit = m.group(0)
            if label == "CARD" and not _luhn_ok(re.sub(r"\D", "", hit)):
                return hit          # a long number that is not a card: leave it readable
            if label == "PHONE" and (_NOT_A_PHONE.match(hit) or len(re.sub(r"\D", "", hit)) < 9):
                return hit          # a date, a time, or too few digits to be a phone number
            return f"[{label}]"
        text = pattern.sub(replace, text)
    return text


def redact_event(_logger, _method, event_dict: dict) -> dict:
    """structlog processor: redact every string value before it is rendered.

    A processor rather than a rule at each call site — `log.info("... q=%r", question)` appears in
    a dozen modules and one forgotten call is a plaintext question on disk. It runs on the whole
    event dict, so both the message and any structured field are covered, including the rendered
    exception text.
    """
    for key, value in event_dict.items():
        if isinstance(value, str):
            event_dict[key] = redact(value)
    return event_dict


class _DailyFileHandler(logging.Handler):
    """Append each record to the current day's file for its category.

    The path is resolved per record rather than cached, which is what makes the rollover free: a
    process running past midnight simply starts writing to tomorrow's directory, with no rotation
    step, no renaming and no handler to re-open. The cost is a `mkdir(exist_ok=True)` per record,
    which is a cached stat call — measured at well under the cost of the write itself.

    Files are opened per record for the same reason: a Celery worker, the API and a Streamlit
    process all log at once, and append-mode writes of a single line are atomic enough on POSIX
    that they do not interleave. Holding a handle per process per day would not be.
    """

    def __init__(self):
        super().__init__()
        self._pruned_for: date | None = None

    def emit(self, record: logging.LogRecord) -> None:
        try:
            today = date.today()
            # Prune once per process per day, on the first write — no scheduler to depend on
            if self._pruned_for != today:
                self._pruned_for = today
                prune_old_logs(today=today)
            # record.name is "rag.pipeline"; the category is keyed on the part after the prefix
            name = record.name.removeprefix("rag.")
            with log_file(name, today).open("a", encoding="utf-8") as f:
                f.write(self.format(record) + "\n")
        except Exception:       # noqa: BLE001 — logging must never break the caller
            self.handleError(record)


def _configure() -> None:
    """Wire structlog into stdlib logging once per process.

    Routed through stdlib rather than structlog's own `PrintLogger` so that libraries already
    logging via `logging` (Celery, uvicorn, SQLAlchemy) land in the same files with the same
    redaction, and so `caplog` keeps working in the tests.
    """
    root = logging.getLogger("rag")
    if root.handlers:
        return
    handler = _DailyFileHandler()
    handler.setFormatter(structlog.stdlib.ProcessorFormatter(
        # Runs for records from structlog *and* from plain `logging` calls in libraries
        foreign_pre_chain=[
            structlog.stdlib.add_log_level,
            structlog.stdlib.add_logger_name,   # a library line must say which logger wrote it
            structlog.processors.TimeStamper(fmt="iso", utc=False),
        ],
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            redact_event,                       # last, so nothing added later escapes it
            structlog.processors.JSONRenderer(),
        ],
    ))
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    root.propagate = False

    structlog.configure(
        processors=[
            structlog.stdlib.add_log_level,
            structlog.stdlib.add_logger_name,
            structlog.stdlib.PositionalArgumentsFormatter(),   # keeps the existing %s/%r calls working
            structlog.processors.TimeStamper(fmt="iso", utc=False),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )


def get_logger(name: str):
    """A logger for one module. `name` also picks the file: see `category`."""
    _configure()
    return structlog.stdlib.get_logger(f"rag.{name}")


def capture_library_logs(*names: str, category_as: str = "app") -> None:
    """Send a third-party library's `logging` output into one of our day files.

    Celery, uvicorn and SQLAlchemy all log through stdlib `logging` to their own handlers, so
    without this their output goes to the console and is lost when the process is not attached to
    a terminal — which is exactly the case for a worker under systemd or in a container.

    `category_as` registers the name in the same routing table `get_logger` uses, so `category()`
    remains the single place that decides which file anything goes to.
    """
    _configure()
    for name in names:
        _CATEGORIES[name] = category_as
        lib = logging.getLogger(name)
        lib.handlers = logging.getLogger("rag").handlers
        lib.setLevel(logging.INFO)
        lib.propagate = False


def fmt_seconds(sec: float) -> str:
    """Seconds by default; fall back to ms when the value is too small to read in seconds."""
    return f"{sec:.3f} s" if sec >= 0.001 else f"{sec * 1000:.2f} ms"


# Trace fields that carry user text. The rest of a trace is ids, scores and timings.
_REDACTED_FIELDS = ("question", "answer", "error", "sql")


def log_query(trace: dict) -> None:
    """Append one query trace to today's queries.jsonl, user-controlled fields redacted.

    Kept separate from the event logs, and in its own format, because it is a different thing: a
    complete record of one query for later analysis, not a line about something that happened.
    A trace also outlives the query that made it, which makes it the more sensitive of the two.
    """
    safe = {k: redact(v) if k in _REDACTED_FIELDS and isinstance(v, str) else v
            for k, v in trace.items()}
    with query_log().open("a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": datetime.now().isoformat(timespec="seconds"), **safe}, ensure_ascii=False) + "\n")


def read_query_log(limit: int = 100) -> list[dict]:
    """The most recent traces, newest first, reading back across days as needed.

    Walks days backwards so the UI's "last 100 queries" does not empty out at midnight.
    """
    rows: list[dict] = []
    days = sorted((d for d in LOG_DIR.glob("*/queries.jsonl")), reverse=True) if LOG_DIR.exists() else []
    for path in days:
        lines = path.read_text(encoding="utf-8").splitlines()
        rows.extend(json.loads(line) for line in reversed(lines) if line.strip())
        if len(rows) >= limit:
            break
    return rows[:limit]
