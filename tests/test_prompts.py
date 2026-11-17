"""Characterization tests for prompt building and citation parsing.

Citation parsing is what makes grounded answers auditable, and it is easy to break: array indexes
in code (`numbers[0]`) look exactly like citation markers.
"""
import pytest

from rag.prompts import ABSTAIN_SENTENCE, build_messages, is_abstention, parse_citations, verify_answer
from rag.retrieval import RetrievedChunk

CHUNKS = [RetrievedChunk(f"doc::{i}", "doc", f"body {i}", 1.0) for i in range(1, 4)]


class TestParseCitations:
    def test_maps_markers_to_chunk_ids(self):
        assert parse_citations("See [1] and [3].", CHUNKS)["cited"] == ["doc::1", "doc::3"]

    def test_flags_markers_outside_the_passage_range(self):
        result = parse_citations("See [1] and [5].", CHUNKS)
        assert result == {"cited": ["doc::1"], "invalid": [5]}

    def test_ignores_indexes_inside_code(self):
        """Fenced blocks and inline code are stripped first, so `arr[2]` is not a citation."""
        answer = "Use ```js\nnumbers[1]\n``` and `arr[2]`, see [3]."
        assert parse_citations(answer, CHUNKS)["cited"] == ["doc::3"]

    def test_markers_are_deduplicated_and_sorted(self):
        assert parse_citations("[3] then [1] then [3]", CHUNKS)["cited"] == ["doc::1", "doc::3"]

    def test_no_citations(self):
        assert parse_citations("No markers here.", CHUNKS) == {"cited": [], "invalid": []}

    def test_empty_answer(self):
        assert parse_citations("", CHUNKS) == {"cited": [], "invalid": []}

    def test_zero_index_is_not_a_citation(self):
        """Passages start at [1], so a bare [0] is an un-backticked array index, not a citation."""
        assert parse_citations("numbers[0] is the first", CHUNKS) == {"cited": [], "invalid": []}

    def test_out_of_range_markers_are_still_invalid(self):
        assert parse_citations("See [9].", CHUNKS)["invalid"] == [9]


class TestIsAbstention:
    def test_detects_the_exact_sentence(self):
        assert is_abstention(ABSTAIN_SENTENCE)

    def test_detects_it_inside_a_longer_answer(self):
        assert is_abstention(f"{ABSTAIN_SENTENCE} The passages cover other topics.")

    def test_normal_answers_are_not_abstentions(self):
        assert not is_abstention("The rate limit is 100 req/min [1].")

    def test_handles_none(self):
        assert not is_abstention(None)


class TestBuildMessages:
    def test_grounded_numbers_passages_and_names_sources(self):
        [system, user] = build_messages("q?", CHUNKS, "grounded")
        assert system["role"] == "system" and "ONLY" in system["content"]
        assert "[1] (source: doc)" in user["content"]
        assert user["content"].endswith("Question: q?")

    def test_naive_sends_unlabelled_context(self):
        [_, user] = build_messages("q?", CHUNKS, "naive")
        assert "[1] (source:" not in user["content"]
        assert "---" in user["content"]

    def test_custom_system_prompt_overrides_the_style_default(self):
        [system, _] = build_messages("q?", CHUNKS, "grounded", system_prompt="Be terse.")
        assert system["content"] == "Be terse."

    def test_history_sits_between_the_system_prompt_and_the_question(self):
        history = [{"role": "user", "content": "earlier q"}, {"role": "assistant", "content": "earlier a"}]
        messages = build_messages("now?", CHUNKS, "grounded", history=history)
        assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
        assert messages[-1]["content"].endswith("Question: now?")

    def test_no_history_keeps_the_original_two_message_shape(self):
        """A stateless query must build exactly what it built before memory existed."""
        assert build_messages("q?", CHUNKS, "grounded") == \
               build_messages("q?", CHUNKS, "grounded", history=[])

    def test_passages_are_attached_only_to_the_current_question(self):
        """`[n]` must number the passages in this turn, so history carries no numbered context."""
        history = [{"role": "user", "content": "earlier q"}, {"role": "assistant", "content": "earlier a"}]
        messages = build_messages("now?", CHUNKS, "grounded", history=history)
        assert sum("Context passages:" in m["content"] for m in messages) == 1
        assert "Context passages:" in messages[-1]["content"]

    def test_history_is_not_folded_into_the_user_message(self):
        """A transcript inside the question is where injected text can pose as an instruction."""
        history = [{"role": "user", "content": "SECRET-MARKER"}]
        messages = build_messages("now?", CHUNKS, "grounded", history=history)
        assert "SECRET-MARKER" not in messages[-1]["content"]

    def test_the_grounded_prompt_tells_the_model_history_is_not_evidence(self):
        """Otherwise a follow-up can be answered from an earlier turn instead of the passages."""
        system = build_messages("q?", CHUNKS, "grounded")[0]["content"]
        assert "not evidence" in system

    def test_unknown_style_is_rejected(self):
        with pytest.raises(ValueError, match="Unknown prompt style"):
            build_messages("q?", CHUNKS, "freeform")


class TestVerifyAnswer:
    CHUNKS = [
        RetrievedChunk("d::1", "d", "The API Gateway rate limit is 100 requests per minute.", 1.0),
        RetrievedChunk("d::2", "d", "Tokens are issued by the Auth Service on login.", 1.0),
    ]

    def test_supported_sentence_passes(self):
        result = verify_answer("The rate limit is 100 requests per minute [1].", self.CHUNKS)
        assert result == {"verified": True, "unsupported": []}

    def test_claim_absent_from_the_cited_passage_is_flagged(self):
        """The failure grounded prompting does not catch: a real citation on an invented claim."""
        result = verify_answer("Redis caches responses for five minutes [2].", self.CHUNKS)
        assert not result["verified"]
        assert result["unsupported"][0]["cited"] == [2]

    def test_only_the_offending_sentence_is_reported(self):
        answer = "The rate limit is 100 requests per minute [1]. JWTs expire after 15 minutes [2]."
        result = verify_answer(answer, self.CHUNKS)
        assert len(result["unsupported"]) == 1
        assert "JWTs expire" in result["unsupported"][0]["sentence"]

    def test_paraphrase_is_tolerated(self):
        """Word overlap, not entailment — rewording must not trip the alarm."""
        assert verify_answer("Requests are limited to 100 per minute [1].", self.CHUNKS)["verified"]

    def test_sentences_without_a_citation_are_not_judged(self):
        """The model often writes a linking sentence; grounded prompting already requires citations."""
        assert verify_answer("Here is a summary. The rate limit is 100 per minute [1].", self.CHUNKS)["verified"]

    def test_answer_with_no_citations_at_all(self):
        assert verify_answer("The rate limit is 100 per minute.", self.CHUNKS)["verified"]

    def test_empty_answer(self):
        assert verify_answer("", self.CHUNKS)["verified"]
