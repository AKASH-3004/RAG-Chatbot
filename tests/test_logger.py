"""Characterization tests for log redaction.

Two failure modes, and the second is the one that kills a log: too little redaction leaves
personal data on disk, too much turns every timestamp and token count into `[PHONE]` and makes
the log useless. Both directions are pinned here.
"""
import json

import pytest

from rag import logger
from rag.logger import redact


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
    def log_file(self, tmp_path, monkeypatch):
        path = tmp_path / "queries.jsonl"
        monkeypatch.setattr(logger, "QUERY_LOG", path)
        monkeypatch.setattr(logger, "LOG_DIR", tmp_path)
        return path

    def written(self, path):
        return json.loads(path.read_text(encoding="utf-8").splitlines()[-1])

    def test_question_is_redacted_on_disk(self, log_file):
        logger.log_query({"question": "my card 4111 1111 1111 1111", "answer": "ok"})
        assert self.written(log_file)["question"] == "my card [CARD]"

    def test_answer_is_redacted_too(self, log_file):
        """An answer can repeat the question back."""
        logger.log_query({"question": "q", "answer": "your card 4111 1111 1111 1111 is on file"})
        assert "[CARD]" in self.written(log_file)["answer"]

    def test_error_text_is_redacted(self, log_file):
        logger.log_query({"question": "q", "error": "failed for a@b.com"})
        assert self.written(log_file)["error"] == "failed for [EMAIL]"

    def test_non_text_fields_are_untouched(self, log_file):
        """Scores, timings and ids must survive exactly — they are the point of the trace."""
        trace = {"question": "q", "usage": {"prompt_tokens": 658}, "timings_s": {"total_s": 2.154},
                 "retrieved": [{"chunk_id": "doc.pdf::8", "score": 0.9312}]}
        logger.log_query(trace)
        row = self.written(log_file)
        assert row["usage"] == {"prompt_tokens": 658}
        assert row["timings_s"] == {"total_s": 2.154}
        assert row["retrieved"][0]["chunk_id"] == "doc.pdf::8"

    def test_a_timestamp_is_added(self, log_file):
        logger.log_query({"question": "q"})
        assert "ts" in self.written(log_file)

    def test_none_values_do_not_crash(self, log_file):
        """An unanswered query logs answer=None."""
        logger.log_query({"question": "q", "answer": None, "error": None})
        assert self.written(log_file)["answer"] is None


class TestRedactFilter:
    def test_formats_arguments_before_redacting(self):
        """The question usually arrives as a %r argument, not in the template."""
        import logging

        record = logging.LogRecord("rag.test", logging.INFO, __file__, 1,
                                   "query | q=%r", ("my card 4111 1111 1111 1111",), None)
        logger._RedactFilter().filter(record)
        assert "[CARD]" in record.getMessage() and "4111" not in record.getMessage()

    def test_record_without_arguments(self):
        import logging

        record = logging.LogRecord("rag.test", logging.INFO, __file__, 1,
                                   "mail a@b.com", (), None)
        logger._RedactFilter().filter(record)
        assert record.getMessage() == "mail [EMAIL]"
