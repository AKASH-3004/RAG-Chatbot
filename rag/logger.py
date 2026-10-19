"""Two log files in logs/:
- rag.log        human-readable events (ingest, queries, errors), rotated at 5MB
- queries.jsonl  one structured JSON trace per query, for later analysis/observability
"""
import json
import logging
from datetime import datetime
from logging.handlers import RotatingFileHandler

from rag import config

LOG_DIR = config.ROOT / "logs"
APP_LOG = LOG_DIR / "rag.log"
QUERY_LOG = LOG_DIR / "queries.jsonl"


def get_logger(name: str) -> logging.Logger:
    root = logging.getLogger("rag")
    if not root.handlers:
        LOG_DIR.mkdir(exist_ok=True)
        handler = RotatingFileHandler(APP_LOG, maxBytes=5_000_000, backupCount=3, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"))
        root.addHandler(handler)
        root.setLevel(logging.INFO)
        root.propagate = False
    return logging.getLogger(f"rag.{name}")


def fmt_seconds(sec: float) -> str:
    """Seconds by default; fall back to ms when the value is too small to read in seconds."""
    return f"{sec:.3f} s" if sec >= 0.001 else f"{sec * 1000:.2f} ms"


def log_query(trace: dict) -> None:
    LOG_DIR.mkdir(exist_ok=True)
    with QUERY_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": datetime.now().isoformat(timespec="seconds"), **trace}, ensure_ascii=False) + "\n")


def read_query_log(limit: int = 100) -> list[dict]:
    if not QUERY_LOG.exists():
        return []
    lines = QUERY_LOG.read_text(encoding="utf-8").splitlines()[-limit:]
    return [json.loads(line) for line in reversed(lines) if line.strip()]
