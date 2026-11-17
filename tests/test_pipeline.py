"""Characterization tests for pipeline decisions that save latency without changing results."""
from dataclasses import replace

from rag import memory
from rag.pipeline import RagResult, _agreed_prefix, _attach_memory, _load_memory
from rag.retrieval import RetrievedChunk
from rag.settings import RagSettings


def chunks(*ids) -> list[RetrievedChunk]:
    return [RetrievedChunk(i, i.split("::")[0], "text", 1.0) for i in ids]


class TestAgreedPrefix:
    def test_full_agreement(self):
        lists = {"dense": chunks("d::1", "d::2"), "lexical": chunks("d::1", "d::2")}
        assert _agreed_prefix(lists) == 2

    def test_agreement_stops_at_the_first_difference(self):
        lists = {"dense": chunks("d::1", "d::2", "d::3"), "lexical": chunks("d::1", "d::9", "d::3")}
        assert _agreed_prefix(lists) == 1

    def test_no_agreement(self):
        lists = {"dense": chunks("d::1"), "lexical": chunks("d::2")}
        assert _agreed_prefix(lists) == 0

    def test_a_single_retriever_never_counts_as_agreement(self):
        """One retriever agreeing with itself says nothing — the reranker still has work to do."""
        assert _agreed_prefix({"dense": chunks("d::1", "d::2")}) == 0

    def test_empty_results(self):
        assert _agreed_prefix({"dense": [], "lexical": []}) == 0

    def test_lists_of_different_lengths(self):
        lists = {"dense": chunks("d::1", "d::2"), "lexical": chunks("d::1")}
        assert _agreed_prefix(lists) == 1


class TestLoadMemory:
    """Memory must be entirely absent unless it is both enabled and given a session."""

    def test_off_by_settings_returns_no_conversation(self):
        settings = replace(RagSettings(), memory=False)
        conversation, query = _load_memory("q?", settings, "some-session", {})
        assert conversation is None and query == "q?"

    def test_on_but_no_session_returns_no_conversation(self):
        """The CLI and the evals call without a session; they must follow the stateless path."""
        settings = replace(RagSettings(), memory=True)
        conversation, query = _load_memory("q?", settings, None, {})
        assert conversation is None and query == "q?"

    def test_a_stateless_call_records_no_memory_timing(self):
        timings = {}
        _load_memory("q?", replace(RagSettings(), memory=False), None, timings)
        assert "memory_load_s" not in timings


class TestAttachMemory:
    def test_nothing_is_attached_without_a_conversation(self):
        result = RagResult("q?", "a", [], RagSettings())
        _attach_memory(result, None, "q?")
        assert result.session_id is None and result.rewritten is None and result.memory == {}

    def test_the_session_id_is_echoed_for_the_client_to_continue(self):
        result = RagResult("q?", "a", [], RagSettings())
        _attach_memory(result, memory.Conversation("sess-1"), "q?")
        assert result.session_id == "sess-1"

    def test_an_unchanged_question_records_no_rewrite(self):
        """A rewrite that changed nothing is noise in the response and in the log."""
        result = RagResult("q?", "a", [], RagSettings())
        _attach_memory(result, memory.Conversation("s"), "q?")
        assert result.rewritten is None

    def test_a_changed_question_is_reported_alongside_the_original(self):
        result = RagResult("and the Pro plan?", "a", [], RagSettings())
        _attach_memory(result, memory.Conversation("s"), "What is the refund window for the Pro plan?")
        assert result.question == "and the Pro plan?"
        assert result.rewritten == "What is the refund window for the Pro plan?"

    def test_turns_used_reports_what_the_prompt_actually_carried(self):
        conversation = memory.Conversation("s", turns=[memory.Turn(0, "q", "a"), memory.Turn(1, "q2", "a2")])
        result = RagResult("q3", "a3", [], RagSettings())
        _attach_memory(result, conversation, "q3")
        assert result.memory == {"turns_used": 2, "resumed": False}
