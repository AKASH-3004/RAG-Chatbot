"""Characterization tests for logging: redaction, per-day files, and routing.

Two failure modes, and the second is the one that kills a log: too little redaction leaves
personal data on disk, too much turns every timestamp and token count into `[PHONE]` and makes
the log useless. Both directions are pinned here.
"""
import json

import pytest

from rag import logger
from rag.logger import category, redact


class TestRedactsIdentifiers:
    @pytest.mark.parametrize("text,label", [
        ("email priya@example.com now", "EMAIL"),
        ("reach me at first.last+tag@sub.example.co.uk", "EMAIL"),
        ("My card is 4111 1111 1111 1111", "CARD"),
        ("card 4111-1111-1111-1111", "CARD"),
        ("card 4111111111111111", "CARD"),
        ("mastercard 5500 0055 5555 5559", "CARD"),
        ("call +91 98765 43210", "PHONE"),
        ("call +1 (555) 123-4567", "PHONE"),
        ("ring 020-7946-0958", "PHONE"),
    ])
    def test_identifier_is_replaced_with_its_label(self, text, label):
        out = redact(text)
        assert f"[{label}]" in out

    def test_several_identifiers_in_one_string(self):
        out = redact("card 4111 1111 1111 1111, mail a@b.com, tel +91 98765 43210")
        assert out.count("[") == 3 and "4111" not in out and "a@b.com" not in out

    def test_surrounding_words_are_kept_so_the_log_stays_readable(self):
        assert redact("what is the refund window for a@b.com?") == \
            "what is the refund window for [EMAIL]?"


class TestLeavesOperationalTextAlone:
    """The expensive mistake: a redactor that eats the log's own content."""

    @pytest.mark.parametrize("text", [
        "What is a closure in JavaScript?",
        "Indexed 4 docs -> 75 chunks (structure) into pgvector in 8.651 s",
        "tokens/chunk avg 137, max 323, over 512: 0",
        "prompt_tokens 658 completion_tokens 35",
        "2026-10-23 17:40:35,863 | INFO    | rag.store | store | added 7 chunks",
        "2026-10-23",
        "23-10-2026",
        "17:40:35",
        "p95_total_s 31.066 s",
        "error SHP-404 means the tracking number was not found",
        "A Sev-1 incident must be acknowledged within 15 minutes",
        "acmecart_sales_fy26.xlsx",
        "chunk_id acmecart_api_handbook.pdf::8",
        "order 1234567890123456 shipped",      # 16 digits, fails Luhn: not a card
        "retrieval=hybrid:bm25+rerank:ms-marco-MiniLM-L-6-v2+dynk:6.0",
        "",
    ])
    def test_unchanged(self, text):
        assert redact(text) == text

    def test_a_long_number_that_passes_luhn_is_still_treated_as_a_card(self):
        """Accepted cost of a checksum-only rule: a Luhn-valid id looks exactly like a card."""
        assert redact("order 4111111111111111") == "order [CARD]"

    def test_a_bare_unseparated_mobile_is_not_caught(self):
        """Deliberate: requiring a separator or a + is what keeps order ids and counts readable.

        Documented as a known gap rather than fixed, because the alternative redacts any run of
        9+ digits — which would hit chunk counts, byte sizes and ids throughout the log.
        """
        assert redact("ring 9876543210 today") == "ring 9876543210 today"


class TestLogQuery:
    @pytest.fixture
    def day_dir(self, tmp_path, monkeypatch):
        """Point the whole logger at a temporary logs/ root."""
        monkeypatch.setattr(logger, "LOG_DIR", tmp_path)
        return tmp_path

    def written(self, day_dir):
        path = next(day_dir.glob("*/queries.jsonl"))
        return json.loads(path.read_text(encoding="utf-8").splitlines()[-1])

    def test_question_is_redacted_on_disk(self, day_dir):
        logger.log_query({"question": "my card 4111 1111 1111 1111", "answer": "ok"})
        assert self.written(day_dir)["question"] == "my card [CARD]"

    def test_answer_is_redacted_too(self, day_dir):
        """An answer can repeat the question back."""
        logger.log_query({"question": "q", "answer": "your card 4111 1111 1111 1111 is on file"})
        assert "[CARD]" in self.written(day_dir)["answer"]

    def test_error_text_is_redacted(self, day_dir):
        logger.log_query({"question": "q", "error": "failed for a@b.com"})
        assert self.written(day_dir)["error"] == "failed for [EMAIL]"

    def test_non_text_fields_are_untouched(self, day_dir):
        """Scores, timings and ids must survive exactly — they are the point of the trace."""
        trace = {"question": "q", "usage": {"prompt_tokens": 658}, "timings_s": {"total_s": 2.154},
                 "retrieved": [{"chunk_id": "doc.pdf::8", "score": 0.9312}]}
        logger.log_query(trace)
        row = self.written(day_dir)
        assert row["usage"] == {"prompt_tokens": 658}
        assert row["timings_s"] == {"total_s": 2.154}
        assert row["retrieved"][0]["chunk_id"] == "doc.pdf::8"

    def test_a_timestamp_is_added(self, day_dir):
        logger.log_query({"question": "q"})
        assert "ts" in self.written(day_dir)

    def test_none_values_do_not_crash(self, day_dir):
        """An unanswered query logs answer=None."""
        logger.log_query({"question": "q", "answer": None, "error": None})
        assert self.written(day_dir)["answer"] is None

    def test_the_trace_lands_in_todays_directory(self, day_dir):
        from datetime import date

        logger.log_query({"question": "q"})
        assert (day_dir / date.today().isoformat() / "queries.jsonl").exists()


class TestReadQueryLog:
    @pytest.fixture
    def day_dir(self, tmp_path, monkeypatch):
        monkeypatch.setattr(logger, "LOG_DIR", tmp_path)
        return tmp_path

    def write(self, day_dir, day, *questions):
        d = day_dir / day
        d.mkdir(parents=True, exist_ok=True)
        (d / "queries.jsonl").write_text(
            "\n".join(json.dumps({"ts": f"{day}T00:00:00", "question": q}) for q in questions) + "\n",
            encoding="utf-8")

    def test_returns_newest_first(self, day_dir):
        self.write(day_dir, "2026-10-27", "first", "second")
        assert [r["question"] for r in logger.read_query_log()] == ["second", "first"]

    def test_reads_back_across_days(self, day_dir):
        """Otherwise the UI's "last 100 queries" empties out at midnight."""
        self.write(day_dir, "2026-10-26", "older")
        self.write(day_dir, "2026-10-27", "newer")
        assert [r["question"] for r in logger.read_query_log()] == ["newer", "older"]

    def test_honours_the_limit(self, day_dir):
        self.write(day_dir, "2026-10-27", *[f"q{i}" for i in range(10)])
        assert len(logger.read_query_log(limit=3)) == 3

    def test_no_logs_yet_is_not_an_error(self, day_dir):
        assert logger.read_query_log() == []


class TestRouting:
    """Which file each logger writes to. A new module must land somewhere sensible by default."""

    @pytest.mark.parametrize("name,expected", [
        ("store", "db"),
        ("cache", "db"),
        ("sheets.store", "db"),
        ("tasks", "celery"),
        ("celery", "celery"),
        ("celery.worker", "celery"),          # a child follows its parent
        ("celery.app.trace", "celery"),
        ("pipeline", "app"),
        ("http", "app"),
        ("sheets.sql", "app"),                # more specific than the "sheets.store" db entry
        ("a_brand_new_module", "app"),        # unregistered falls through, never crashes
    ])
    def test_category(self, name, expected):
        assert category(name) == expected

    def test_log_file_is_per_day_and_per_category(self, tmp_path, monkeypatch):
        from datetime import date

        monkeypatch.setattr(logger, "LOG_DIR", tmp_path)
        today = date.today().isoformat()
        assert logger.log_file("pipeline").relative_to(tmp_path).as_posix() == f"{today}/app.log"
        assert logger.log_file("store").relative_to(tmp_path).as_posix() == f"{today}/db.log"
        assert logger.log_file("tasks").relative_to(tmp_path).as_posix() == f"{today}/celery.log"


class TestRedactEventProcessor:
    """Redaction runs on the whole event dict, so no call site has to remember it."""

    def test_redacts_the_message(self):
        out = logger.redact_event(None, None, {"event": "query q=my card 4111 1111 1111 1111"})
        assert out["event"] == "query q=my card [CARD]"

    def test_redacts_structured_fields_too(self):
        out = logger.redact_event(None, None, {"event": "query", "question": "mail a@b.com"})
        assert out["question"] == "mail [EMAIL]"

    def test_redacts_rendered_exception_text(self):
        """The case a per-call-site rule misses: PII inside a traceback."""
        out = logger.redact_event(None, None,
                                  {"event": "failed", "exception": "ValueError: card 4111 1111 1111 1111"})
        assert "[CARD]" in out["exception"] and "4111 1111" not in out["exception"]

    def test_leaves_non_string_values_alone(self):
        out = logger.redact_event(None, None, {"event": "query", "top_k": 5, "scores": [0.9, 0.8]})
        assert out["top_k"] == 5 and out["scores"] == [0.9, 0.8]


class TestRetention:
    @pytest.fixture
    def day_dir(self, tmp_path, monkeypatch):
        monkeypatch.setattr(logger, "LOG_DIR", tmp_path)
        return tmp_path

    def make_days(self, day_dir, *names):
        for n in names:
            (day_dir / n).mkdir(parents=True, exist_ok=True)
            (day_dir / n / "app.log").write_text("{}\n", encoding="utf-8")

    def test_removes_directories_older_than_the_window(self, day_dir):
        from datetime import date

        self.make_days(day_dir, "2026-09-01", "2026-10-27")
        removed = logger.prune_old_logs(keep_days=30, today=date(2026, 10, 27))
        assert removed == ["2026-09-01"]
        assert not (day_dir / "2026-09-01").exists()
        assert (day_dir / "2026-10-27").exists()

    def test_keeps_everything_inside_the_window(self, day_dir):
        from datetime import date

        self.make_days(day_dir, "2026-10-20", "2026-10-27")
        assert logger.prune_old_logs(keep_days=30, today=date(2026, 10, 27)) == []

    def test_ignores_anything_that_is_not_a_day_directory(self, day_dir):
        """The pre-existing rag.log and queries.jsonl must survive untouched."""
        (day_dir / "rag.log").write_text("old format\n", encoding="utf-8")
        (day_dir / "archive").mkdir()
        from datetime import date

        logger.prune_old_logs(keep_days=0, today=date(2026, 10, 27))
        assert (day_dir / "rag.log").exists()
        assert (day_dir / "archive").exists()

    def test_no_logs_directory_is_not_an_error(self, tmp_path, monkeypatch):
        monkeypatch.setattr(logger, "LOG_DIR", tmp_path / "missing")
        assert logger.prune_old_logs() == []
