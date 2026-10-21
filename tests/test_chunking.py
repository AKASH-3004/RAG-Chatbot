"""Characterization tests for chunking.

Structure-aware chunking was the single biggest win in the project (Hit@1 0.76 -> 0.92, prompt
tokens 2685 -> 1005), so its rules are pinned here: never cut a code block, size in tokens, and
keep one topic per chunk.
"""
import pytest

from rag.chunking import chunk_fixed, chunk_parent_child, chunk_structure
from rag.embedder import count_tokens

DOC = """# Handbook

Intro paragraph.

## 1. Variables

Variables hold values.

```javascript
const a = 1;

const b = 2;
```

## 2. Loops

### For Loop

Counts up.

### While Loop

Repeats while true.
"""


class TestChunkFixed:
    def test_splits_on_word_count_with_overlap(self):
        # step = size - overlap = 30, so starts are 0/30/60; the chunk at 60 reaches the end
        text = " ".join(str(i) for i in range(100))
        chunks = chunk_fixed("f.md", text, size=40, overlap=10)
        assert len(chunks) == 3
        assert chunks[0].text.split()[-10:] == chunks[1].text.split()[:10]

    def test_ids_are_source_and_position(self):
        assert chunk_fixed("f.md", "a b c", size=2, overlap=0)[0].chunk_id == "f.md::0"

    def test_rejects_overlap_at_or_above_size(self):
        with pytest.raises(ValueError, match="overlap"):
            chunk_fixed("f.md", "a b c", size=10, overlap=10)


class TestChunkStructure:
    def test_one_chunk_per_section(self):
        titles = [c.text.splitlines()[0] for c in chunk_structure("d.md", DOC, headers=True)]
        assert any("1. Variables" in t for t in titles)
        assert any("2. Loops" in t for t in titles)

    def test_never_splits_a_code_block(self):
        """A blank line inside a fence must not end the block."""
        for c in chunk_structure("d.md", DOC, headers=False):
            assert c.text.count("```") % 2 == 0

    def test_respects_the_token_budget(self):
        for c in chunk_structure("d.md", DOC * 5, max_tokens=120, headers=True):
            assert count_tokens(c.text) <= 120

    def test_headers_add_a_section_breadcrumb(self):
        with_headers = chunk_structure("d.md", DOC, headers=True)
        assert all(c.text.startswith("Section: ") for c in with_headers)
        assert not any(c.text.startswith("Section: ") for c in chunk_structure("d.md", DOC, headers=False))

    def test_subsections_pack_with_their_parent(self):
        """'For Loop' and 'While Loop' belong with '2. Loops', not as chunks of their own."""
        loops = [c for c in chunk_structure("d.md", DOC, headers=True) if "2. Loops" in c.text]
        assert len(loops) == 1
        assert "For Loop" in loops[0].text and "While Loop" in loops[0].text

    def test_heading_only_sections_are_skipped(self):
        chunks = chunk_structure("d.md", "# Title Only\n\n## Also Empty\n", headers=False)
        assert chunks == []

    def test_plain_text_without_headings_still_chunks(self):
        text = " ".join(f"word{i}" for i in range(400))
        chunks = chunk_structure("d.md", text, max_tokens=100, headers=False)
        assert len(chunks) > 1

    def test_a_single_long_line_is_split_within_budget(self):
        """One long paragraph on one line used to become a single oversized chunk, which the
        embedder and reranker then truncated at 512 tokens without saying so."""
        for text in (" ".join(f"word{i}" for i in range(400)),   # no sentence boundaries at all
                     "This is a sentence. " * 100):              # ordinary prose, one line
            chunks = chunk_structure("d.md", text, max_tokens=100, headers=False)
            assert len(chunks) > 1
            assert all(count_tokens(c.text) <= 100 for c in chunks)

    def test_split_text_keeps_every_word(self):
        text = " ".join(f"word{i}" for i in range(400))
        chunks = chunk_structure("d.md", text, max_tokens=100, headers=False)
        assert " ".join(c.text for c in chunks).split() == text.split()


class TestChunkParentChild:
    def test_children_are_smaller_than_parents_and_link_back(self):
        children = chunk_parent_child("d.md", DOC, parent_max_tokens=400, child_max_tokens=40, headers=True)
        assert children, "expected at least one child"
        for c in children:
            assert c.parent_id and c.parent_text
            assert len(c.text) <= len(c.parent_text)

    def test_child_ids_extend_the_parent_id(self):
        for c in chunk_parent_child("d.md", DOC, child_max_tokens=40, headers=False):
            assert c.chunk_id.startswith(f"{c.parent_id}.")
