"""Characterization tests for the shared query cache.

The risk a cache adds is serving a stale or wrong answer, so the key — what counts as "the same
question" — matters more than the speed. These pin that.
"""
from dataclasses import dataclass

import pytest

from rag import cache
from rag.settings import RagSettings


@dataclass
class _Settings:
    top_k: int = 5
    model: str = "m"


class TestMakeKey:
    def test_same_inputs_give_the_same_key(self):
        a = cache.make_key("answer", "q?", _Settings())
        b = cache.make_key("answer", "q?", _Settings())
        assert a == b

    def test_surrounding_whitespace_is_ignored(self):
        assert cache.make_key("answer", "  q?  ", _Settings()) == cache.make_key("answer", "q?", _Settings())

    def test_different_question(self):
        assert cache.make_key("answer", "a?", _Settings()) != cache.make_key("answer", "b?", _Settings())

    def test_different_settings_are_a_different_question(self):
        """Same words, different top_k, different answer — so it must not share a cache entry."""
        assert cache.make_key("answer", "q?", _Settings(top_k=5)) != \
               cache.make_key("answer", "q?", _Settings(top_k=3))

    def test_a_re_ingest_invalidates_entries(self):
        """The index build time is part of the key, so new content never returns an old answer."""
        assert cache.make_key("answer", "q?", _Settings(), "2026-01-01") != \
               cache.make_key("answer", "q?", _Settings(), "2026-01-02")

    def test_retrieval_and_answer_are_separate_namespaces(self):
        assert cache.make_key("retrieval", "q?", _Settings()) != cache.make_key("answer", "q?", _Settings())

    def test_works_with_the_real_settings_dataclass(self):
        assert cache.make_key("answer", "q?", RagSettings()).startswith(f"rag:{cache.SCHEMA_VERSION}:answer:")


class TestConversationalKeys:
    """The bug memory would otherwise introduce: a follow-up is the same text in every conversation
    that asks it, with a different correct answer in each."""

    def test_the_same_follow_up_in_two_conversations_is_two_questions(self):
        assert cache.make_key("answer", "and the Pro plan?", _Settings(), None, "digest-a") != \
               cache.make_key("answer", "and the Pro plan?", _Settings(), None, "digest-b")

    def test_the_same_history_shares_an_entry(self):
        assert cache.make_key("answer", "and the Pro plan?", _Settings(), None, "digest-a") == \
               cache.make_key("answer", "and the Pro plan?", _Settings(), None, "digest-a")

    def test_a_stateless_query_keeps_the_key_it_had_before_memory_existed(self):
        """No history must not change the key, or memory silently invalidates every cached answer."""
        assert cache.make_key("answer", "q?", _Settings()) == \
               cache.make_key("answer", "q?", _Settings(), None, None)

    def test_history_also_scopes_the_semantic_comparison_list(self):
        """Follow-ups are short, so two unrelated ones score far higher against each other than
        two full questions would — comparing them across conversations is the wrong-answer case."""
        assert cache._vector_key("answer", _Settings(), None, "digest-a") != \
               cache._vector_key("answer", _Settings(), None, "digest-b")

    def test_a_stateless_comparison_list_is_unchanged(self):
        assert cache._vector_key("answer", _Settings(), None) == \
               cache._vector_key("answer", _Settings(), None, None)


@pytest.mark.skipif(not cache.available(), reason="Redis not reachable")
class TestRoundTrip:
    def test_stores_and_returns_a_value(self):
        key = cache.make_key("answer", "round trip test", _Settings())
        cache.set(key, {"answer": "cached"}, ttl_s=30)
        assert cache.get(key) == {"answer": "cached"}

    def test_missing_key_is_a_miss(self):
        assert cache.get("rag:v1:answer:definitely-not-stored") is None

    def test_corrupt_entry_is_dropped_rather_than_raised(self):
        key = "rag:v1:answer:corrupt-test"
        cache._client().setex(key, 30, "{not json")
        assert cache.get(key) is None
        assert cache._client().get(key) is None  # removed, so the next call recomputes


@pytest.mark.skipif(not cache.available(), reason="Redis not reachable")
class TestSemanticCache:
    """The threshold is the safety boundary: too low and the cache answers the wrong question.

    Measured on this corpus — real paraphrases score 0.914–0.977, while questions that look alike
    but need different answers top out at 0.872. These pin both sides of that gap.
    """

    SETTINGS = RagSettings(semantic_cache=True)

    def _remember(self, question: str, answer: str):
        key = cache.make_key("answer", question, self.SETTINGS, "test-index")
        cache.set(key, {"answer": answer, "chunks": [], "citations": {}, "verification": {},
                        "usage": {}, "route": "retrieval", "sql": {}, "timings_s": {}}, ttl_s=60)
        cache.remember_question("answer", question, self.SETTINGS, "test-index", ttl_s=60)

    def test_a_paraphrase_reuses_the_answer(self):
        self._remember("What is the base URL of the AcmeCart API?", "https://api.acmecart.example/v2")
        hit = cache.find_similar("answer", "What base URL do AcmeCart API requests go to?",
                                 self.SETTINGS, "test-index")
        assert hit and hit["answer"] == "https://api.acmecart.example/v2"
        assert hit["semantic_match"]["similarity"] >= 0.93

    def test_a_question_that_only_looks_similar_is_a_miss(self):
        """Both are about Sev-1 incidents and score 0.807 — close, but they need different answers."""
        self._remember("How quickly must a Sev-1 incident be acknowledged?", "Within 15 minutes.")
        assert cache.find_similar("answer", "When is a postmortem due after a Sev-1 incident?",
                                  self.SETTINGS, "test-index") is None

    def test_an_unrelated_question_is_a_miss(self):
        self._remember("What is a closure in JavaScript?", "A function that keeps its scope.")
        assert cache.find_similar("answer", "Which region generated the most revenue?",
                                  self.SETTINGS, "test-index") is None

    def test_a_higher_threshold_rejects_a_borderline_match(self):
        self._remember("What is a closure in JavaScript?", "A function that keeps its scope.")
        question = "Explain closures in JavaScript."
        assert cache.find_similar("answer", question, self.SETTINGS, "test-index", threshold=0.90)
        assert cache.find_similar("answer", question, self.SETTINGS, "test-index", threshold=0.999) is None

    def test_a_re_ingest_isolates_stored_questions(self):
        self._remember("What is a closure in JavaScript?", "old answer")
        assert cache.find_similar("answer", "Explain closures in JavaScript.",
                                  self.SETTINGS, "different-index") is None

    def test_no_stored_questions_is_a_miss(self):
        assert cache.find_similar("answer", "anything", self.SETTINGS, "empty-index-scope") is None
