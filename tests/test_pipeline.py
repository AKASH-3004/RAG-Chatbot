"""Characterization tests for pipeline decisions that save latency without changing results."""
from rag.pipeline import _agreed_prefix
from rag.retrieval import RetrievedChunk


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
