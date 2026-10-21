"""Characterization tests for context assembly (dedup, merge, parent expansion).

Merging is where a citation bug lived: a merged passage kept both "Section:" headers, so the model
cited [2] when only [1] existed. These tests pin the fixed behaviour.
"""
from rag.context import dedup, expand_to_parents, merge_adjacent
from rag.retrieval import RetrievedChunk


def chunk(chunk_id, text="text", score=1.0, **kw) -> RetrievedChunk:
    return RetrievedChunk(chunk_id, chunk_id.split("::")[0], text, score, **kw)


class TestDedup:
    def test_keeps_distinct_chunks(self):
        chunks = [chunk("d::1", "alpha beta gamma"), chunk("d::2", "completely different words")]
        assert len(dedup(chunks)) == 2

    def test_drops_a_near_identical_lower_ranked_chunk(self):
        chunks = [chunk("d::1", "alpha beta gamma delta"), chunk("d::2", "alpha beta gamma delta")]
        assert [c.chunk_id for c in dedup(chunks)] == ["d::1"]

    def test_similar_but_below_threshold_is_kept(self):
        # 4 shared of 5 total words = 0.8 overlap, under the 0.9 default
        chunks = [chunk("d::1", "alpha beta gamma delta"), chunk("d::2", "alpha beta gamma delta extra")]
        assert len(dedup(chunks)) == 2


class TestMergeAdjacent:
    def test_neighbours_become_one_passage_in_reading_order(self):
        merged = merge_adjacent([chunk("d::2", "second"), chunk("d::1", "first")])
        assert len(merged) == 1
        assert merged[0].chunk_id == "d::1+d::2"
        assert merged[0].text == "first\n\nsecond"

    def test_non_neighbours_stay_separate(self):
        merged = merge_adjacent([chunk("d::1"), chunk("d::5")])
        assert [c.chunk_id for c in merged] == ["d::1", "d::5"]

    def test_different_documents_never_merge(self):
        merged = merge_adjacent([chunk("a::1"), chunk("b::2")])
        assert len(merged) == 2

    def test_merged_passage_keeps_only_the_first_section_header(self):
        """Two headers in one passage made the model cite a passage number that didn't exist."""
        a = chunk("d::1", "Section: Doc > One\n\nfirst body")
        b = chunk("d::2", "Section: Doc > Two\n\nsecond body")
        assert merge_adjacent([a, b])[0].text.count("Section:") == 1

    def test_records_which_chunks_were_merged(self):
        merged = merge_adjacent([chunk("d::1"), chunk("d::2")])
        assert merged[0].ranks == {"merged": ["d::1", "d::2"]}

    def test_group_keeps_the_best_score(self):
        merged = merge_adjacent([chunk("d::1", score=0.4), chunk("d::2", score=0.9)])
        assert merged[0].score == 0.9


class TestExpandToParents:
    def test_child_is_replaced_by_its_parent(self):
        child = chunk("p::1.0", "child text", parent_id="p::1", parent_text="full parent section")
        [out] = expand_to_parents([child])
        assert (out.chunk_id, out.text) == ("p::1", "full parent section")
        assert out.ranks["matched_child"] == "p::1.0"

    def test_several_children_of_one_parent_collapse(self):
        kids = [chunk(f"p::1.{i}", parent_id="p::1", parent_text="parent") for i in range(3)]
        assert len(expand_to_parents(kids)) == 1

    def test_chunks_without_a_parent_pass_through(self):
        plain = chunk("d::1")
        assert expand_to_parents([plain]) == [plain]
