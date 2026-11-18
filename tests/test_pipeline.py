"""Characterization tests for pipeline decisions that save latency without changing results."""
from dataclasses import replace

import pytest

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


class TestRewriteGating:
    """The gate is the main latency optimisation: it must keep self-contained questions off the
    rewrite path entirely, not merely discard the rewrite afterwards."""

    def _settings(self, **over):
        return replace(RagSettings(), **{"memory": True, "rewrite_queries": True, **over})

    def test_a_self_contained_question_never_calls_the_rewriter(self, monkeypatch):
        # One turn of history, so the gate is what declines rather than the empty-conversation
        # short-circuit below it
        monkeypatch.setattr("rag.pipeline.depends_on_history", lambda _q: False)
        monkeypatch.setattr("rag.memory.load", lambda *a, **k:
                            memory.Conversation("s", turns=[memory.Turn(0, "q", "a")]))
        monkeypatch.setattr("rag.memory.rewrite_question",
                            lambda *a: pytest.fail("the gate should have skipped the rewrite"))
        timings = {}
        _conversation, query = _load_memory("What are the support hours?", self._settings(), "s", timings)
        assert query == "What are the support hours?"
        assert "gate_s" in timings and "rewrite_s" not in timings

    def test_the_first_turn_of_a_conversation_pays_for_neither_gate_nor_rewrite(self, monkeypatch):
        """An empty conversation has nothing to resolve a reference against, so the cheapest
        possible path is the correct one — and the gate's verdict would be meaningless anyway."""
        monkeypatch.setattr("rag.memory.load", lambda *a, **k: memory.Conversation("s"))
        monkeypatch.setattr("rag.pipeline.depends_on_history",
                            lambda _q: pytest.fail("nothing to depend on in an empty conversation"))
        monkeypatch.setattr("rag.memory.rewrite_question",
                            lambda *a: pytest.fail("there is no history to rewrite against"))
        timings = {}
        _conversation, query = _load_memory("and what about theirs?", self._settings(), "s", timings)
        assert query == "and what about theirs?"
        assert "gate_s" not in timings and "rewrite_s" not in timings

    def test_a_dependent_question_is_rewritten(self, monkeypatch):
        monkeypatch.setattr("rag.pipeline.depends_on_history", lambda _q: True)
        monkeypatch.setattr("rag.memory.load", lambda *a, **k:
                            memory.Conversation("s", turns=[memory.Turn(0, "q", "a")]))
        monkeypatch.setattr("rag.memory.rewrite_question", lambda *a: "resolved question")
        timings = {}
        _conversation, query = _load_memory("and theirs?", self._settings(), "s", timings)
        assert query == "resolved question"
        assert "rewrite_s" in timings

    def test_rewriting_can_be_turned_off_without_turning_memory_off(self, monkeypatch):
        """History still reaches the prompt; only the extra LLM call goes away."""
        monkeypatch.setattr("rag.memory.load", lambda *a, **k: memory.Conversation("s"))
        monkeypatch.setattr("rag.pipeline.depends_on_history",
                            lambda _q: pytest.fail("the gate should not run when rewriting is off"))
        timings = {}
        conversation, query = _load_memory("and theirs?", self._settings(rewrite_queries=False),
                                           "s", timings)
        assert conversation is not None and query == "and theirs?"
        assert "gate_s" not in timings

    def test_a_rolled_over_session_recovers_its_history_for_a_dependent_question(self, monkeypatch):
        """Soft expiry: a follow-up arriving just after the idle timeout resolves against the
        conversation it replaced instead of retrieving on a dangling reference."""
        rolled = memory.Conversation("new", previous_session_id="old", resumed=True)
        recovered = memory.Conversation("new", turns=[memory.Turn(0, "earlier q", "earlier a")],
                                        previous_session_id="old", resumed=True)
        monkeypatch.setattr("rag.memory.load", lambda *a, **k: rolled)
        monkeypatch.setattr("rag.memory.resume_previous", lambda _c: recovered)
        monkeypatch.setattr("rag.pipeline.depends_on_history", lambda _q: True)
        monkeypatch.setattr("rag.memory.rewrite_question",
                            lambda _q, conversation, _m: f"resolved from {len(conversation.turns)} turn(s)")
        _conversation, query = _load_memory("and theirs?", self._settings(), "old", {})
        assert query == "resolved from 1 turn(s)"

    def test_a_self_contained_question_does_not_pay_to_resume(self, monkeypatch):
        """The extra read happens on one turn, only when the question actually needs it."""
        rolled = memory.Conversation("new", previous_session_id="old", resumed=True)
        monkeypatch.setattr("rag.memory.load", lambda *a, **k: rolled)
        monkeypatch.setattr("rag.pipeline.depends_on_history", lambda _q: False)
        monkeypatch.setattr("rag.memory.resume_previous",
                            lambda _c: pytest.fail("should not resume for a self-contained question"))
        _load_memory("What are the support hours?", self._settings(), "old", {})
