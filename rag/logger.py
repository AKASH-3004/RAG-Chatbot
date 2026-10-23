"""Two log files in logs/:
- rag.log        human-readable events (ingest, queries, errors), rotated at 5MB
- queries.jsonl  one structured JSON trace per query, for later analysis/observability

Both record what users typed, so both are redacted on the way out (see `redact`). A question is
the one field a user controls completely, and a trace is kept for analysis long after the query —
measured before writing this: a card number and an email address reached both files in plaintext.
"""
import json
import logging
import re
from datetime import datetime
from logging.handlers import RotatingFileHandler

from rag import config

LOG_DIR = config.ROOT / "logs"
APP_LOG = LOG_DIR / "rag.log"
QUERY_LOG = LOG_DIR / "queries.jsonl"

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


class _RedactFilter(logging.Filter):
    """Redact every record on its way to the file.

    A filter rather than a rule at each call site: `log.info("... q=%r", question)` appears in
    several modules, and one forgotten call is a plaintext question on disk. Applied to the
    handler, so it covers whatever any module logs, including exception text.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        # Format here so arguments are redacted too — the question usually arrives as an arg,
        # and `record.msg` alone would only be the template.
        record.msg, record.args = redact(record.getMessage()), ()
        return True


def get_logger(name: str) -> logging.Logger:
    root = logging.getLogger("rag")
    if not root.handlers:
        LOG_DIR.mkdir(exist_ok=True)
        handler = RotatingFileHandler(APP_LOG, maxBytes=5_000_000, backupCount=3, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"))
        handler.addFilter(_RedactFilter())
        root.addHandler(handler)
        root.setLevel(logging.INFO)
        root.propagate = False
    return logging.getLogger(f"rag.{name}")


def fmt_seconds(sec: float) -> str:
    """Seconds by default; fall back to ms when the value is too small to read in seconds."""
    return f"{sec:.3f} s" if sec >= 0.001 else f"{sec * 1000:.2f} ms"


# Trace fields that carry user text. The rest of a trace is ids, scores and timings.
_REDACTED_FIELDS = ("question", "answer", "error", "sql")


def log_query(trace: dict) -> None:
    """Append one query trace, with the user-controlled fields redacted.

    A trace is kept for analysis long after the query, so it is the more sensitive of the two
    logs: a question is whatever the user typed, and an answer can repeat it back.
    """
    LOG_DIR.mkdir(exist_ok=True)
    safe = {k: redact(v) if k in _REDACTED_FIELDS and isinstance(v, str) else v
            for k, v in trace.items()}
    with QUERY_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": datetime.now().isoformat(timespec="seconds"), **safe}, ensure_ascii=False) + "\n")


def read_query_log(limit: int = 100) -> list[dict]:
    if not QUERY_LOG.exists():
        return []
    lines = QUERY_LOG.read_text(encoding="utf-8").splitlines()[-limit:]
    return [json.loads(line) for line in reversed(lines) if line.strip()]
