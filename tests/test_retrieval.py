"""Characterization tests for retrieval: the code-aware tokenizer and RRF fusion.

These pin the behaviour the pipeline was tuned against — the BM25 tokenizer is what fixed
exact_term recall (0.50 -> 1.00), so a "harmless" change to it is a silent regression.
"""
from rag.retrieval import RetrievedChunk, rrf_fuse, tokenize


def chunk(chunk_id: str, text: str = "text", score: float = 0.0) -> RetrievedChunk:
    return RetrievedChunk(chunk_id, chunk_id.split("::")[0], text, score)


class TestTokenize:
    def test_keeps_operators_as_tokens(self):
        """Symbols survive tokenization — this is why `??` and `%` questions retrieve at all."""
        assert tokenize("What does the ?? operator do?") == ["??", "operator"]
        assert tokenize("a % b === c") == ["%", "b", "===", "c"]

    def test_drops_stopwords_and_sentence_punctuation(self):
        assert tokenize("What does the operator do?") == ["operator"]

    def test_strips_plurals_but_not_double_s(self):
        assert tokenize("operators arrays") == ["operator", "array"]
        assert tokenize("class") == ["class"]  # 'ss' ending is left alone

    def test_lowercases_and_splits_on_dots(self):
        # A lone "." is sentence punctuation and is dropped, so dotted names split into parts.
        # Good enough for BM25 (both halves still match), but it is not an identifier-aware split.
        assert tokenize("JSON.stringify") == ["json", "stringify"]


class TestRrfFuse:
    def test_chunk_ranked_well_by_both_retrievers_wins(self):
        dense = [chunk("d::1"), chunk("d::2")]
        lexical = [chunk("d::2"), chunk("d::3")]
        fused = rrf_fuse({"dense": dense, "lexical": lexical}, k=3)
        assert [c.chunk_id for c in fused] == ["d::2", "d::1", "d::3"]

    def test_records_each_retriever_rank(self):
        fused = rrf_fuse({"dense": [chunk("d::1")], "lexical": [chunk("d::1")]}, k=1)
        assert fused[0].ranks == {"dense": 1, "lexical": 1}

    def test_score_is_sum_of_reciprocal_ranks(self):
        fused = rrf_fuse({"dense": [chunk("d::1")], "lexical": [chunk("d::1")]}, k=1, rrf_k=60)
        assert fused[0].score == 2 / 61

    def test_respects_k(self):
        lists = {"dense": [chunk(f"d::{i}") for i in range(5)]}
        assert len(rrf_fuse(lists, k=2)) == 2

    def test_empty_input(self):
        assert rrf_fuse({}, k=5) == []
