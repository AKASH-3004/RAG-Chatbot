"""Characterization tests for incremental ingestion.

Two behaviours matter beyond "it works": adding one document must not disturb the rest of the
corpus, and a source file is only deleted once its chunks are committed — a failed ingest that
ate the upload would be unrecoverable.
"""
import pytest

from rag.ingest import IngestOptions, _merge_index_meta, _strategies_in, add_documents, remove_documents
from rag.store import get_store, index_meta

import numpy as np

pytestmark = pytest.mark.skipif(not get_store().sources(), reason="no index built")

# A zero-row write: `add_documents` deletes nothing (no sources) and rewrites only the meta row
_EMPTY_VECTORS = np.zeros((0, 384), dtype=np.float32)


@pytest.fixture(autouse=True)
def restore_index_meta():
    """These tests write to the real index, so put its metadata back afterwards.

    Without this, `test_options_are_honoured` left the whole index labelled
    `fixed_words / chunk_size: 10` — which then appeared in `/index` and in an eval's header, and
    cost a debugging session chasing an index that looked corrupt but was not.
    """
    before = index_meta()
    yield
    store = get_store()
    if before and index_meta() != before:
        # Restored through the store's own writer rather than a test-only API. A rebuild would
        # be correct too, but it re-embeds the corpus on every test.
        store.add_documents([], _EMPTY_VECTORS, before)

DOC = "# Widget Policy\n\n## Returns\n\nWidgets may be returned within 45 days of purchase.\n"


@pytest.fixture
def uploaded(tmp_path):
    """A file outside data/raw, as an upload would be."""
    path = tmp_path / "_test_widget_policy.md"
    path.write_text(DOC)
    yield path
    remove_documents([path.name]) if path.name in get_store().sources() else None


class TestAddDocuments:
    def test_adds_the_document_and_leaves_the_others_alone(self, uploaded):
        before = get_store().sources()
        stats = add_documents([uploaded], delete_after=False)
        after = get_store().sources()
        assert stats["chunks"] > 0
        assert after[uploaded.name] == stats["chunks"]
        assert all(after[name] == count for name, count in before.items())

    def test_deletes_the_source_file_after_committing(self, uploaded):
        add_documents([uploaded], delete_after=True)
        assert not uploaded.exists()

    def test_keeps_the_source_file_when_asked_to(self, uploaded):
        add_documents([uploaded], delete_after=False)
        assert uploaded.exists()

    def test_re_adding_replaces_rather_than_duplicates(self, uploaded, tmp_path):
        """A document's chunk ids are only unique within that document, so old chunks must go."""
        first = add_documents([uploaded], delete_after=False)["chunks"]
        uploaded.write_text(DOC + "\n## Shipping\n\nShipping takes 3 days.\n")
        add_documents([uploaded], delete_after=False)
        assert get_store().sources()[uploaded.name] > first

    def test_the_index_build_time_moves_so_caches_invalidate(self, uploaded):
        before = get_store().meta()["built_at"]
        add_documents([uploaded], delete_after=False)
        assert get_store().meta()["built_at"] > before


class TestRejectedInput:
    def test_empty_list(self):
        with pytest.raises(ValueError, match="No documents"):
            add_documents([])

    def test_unsupported_file_type(self, tmp_path):
        path = tmp_path / "notes.rtf"
        path.write_text("x")
        with pytest.raises(ValueError, match="Unsupported file type"):
            add_documents([path])

    def test_missing_file(self, tmp_path):
        with pytest.raises(ValueError, match="not found"):
            add_documents([tmp_path / "nope.md"])

    def test_a_rejected_batch_leaves_every_file_in_place(self, tmp_path):
        """Validation runs over the whole batch first, so one bad file cannot consume the good ones."""
        good, bad = tmp_path / "good.md", tmp_path / "bad.rtf"
        good.write_text(DOC)
        bad.write_text("x")
        with pytest.raises(ValueError):
            add_documents([good, bad])
        assert good.exists() and bad.exists()

    def test_empty_document_is_rejected(self, tmp_path):
        path = tmp_path / "empty.md"
        path.write_text("")
        with pytest.raises(ValueError, match="No text"):
            add_documents([path])


class TestRemoveDocuments:
    def test_removes_only_the_named_document(self, uploaded):
        add_documents([uploaded], delete_after=False)
        before = get_store().sources()
        remove_documents([uploaded.name])
        after = get_store().sources()
        assert uploaded.name not in after
        assert all(after[name] == count for name, count in before.items() if name != uploaded.name)

    def test_unknown_document_is_rejected(self):
        with pytest.raises(ValueError, match="Not indexed"):
            remove_documents(["never_uploaded.md"])

    def test_empty_list(self):
        with pytest.raises(ValueError, match="No documents"):
            remove_documents([])


def test_options_are_honoured(uploaded):
    add_documents([uploaded], IngestOptions(chunking="fixed_words", size=10, overlap=2), delete_after=False)
    assert get_store().sources()[uploaded.name] > 1  # tiny chunks produce several


class TestIndexMetaOnPartialWrites:
    """Adding one document must not relabel the whole index.

    `built_at` from this row is the query cache key and `/index` reports these numbers, so wrong
    metadata is not cosmetic.
    """

    PREVIOUS = {"chunking": "structure", "chunks": 75, "docs": 4, "avg_tokens": 137,
                "max_tokens_seen": 323, "chunks_over_512": 0, "embed_model": "old",
                "vector_store": "pgvector", "built_at": "old", "max_tokens": 400}
    ADDED = {"chunking": "fixed_words", "chunks": 15, "docs": 5, "avg_tokens": 10,
             "max_tokens_seen": 13, "chunks_over_512": 0, "embed_model": "new",
             "vector_store": "pgvector", "built_at": "new", "chunk_size": 10, "overlap": 2}

    def merged(self, **kw):
        return _merge_index_meta(self.PREVIOUS, self.ADDED, chunks_added=15, total_chunks=90, **kw)

    def test_chunk_count_is_the_index_not_the_document(self):
        assert self.merged()["chunks"] == 90

    def test_avg_tokens_is_weighted_across_old_and_new(self):
        # (137*75 + 10*15) / 90 — not 10, which described only the added document
        assert self.merged()["avg_tokens"] == round((137 * 75 + 10 * 15) / 90)

    def test_max_tokens_seen_is_not_lowered(self):
        assert self.merged()["max_tokens_seen"] == 323

    def test_mixed_chunking_is_labelled_honestly(self):
        assert self.merged()["chunking"] == "mixed (fixed_words+structure)"

    def test_same_strategy_is_not_labelled_mixed(self):
        same = _merge_index_meta(self.PREVIOUS, {**self.ADDED, "chunking": "structure"},
                                 chunks_added=15, total_chunks=90)
        assert same["chunking"] == "structure"

    def test_label_does_not_nest_on_repeated_writes(self):
        once = self.merged()
        twice = _merge_index_meta(once, self.ADDED, chunks_added=15, total_chunks=105)
        assert twice["chunking"] == "mixed (fixed_words+structure)"

    def test_built_at_and_model_come_from_the_new_write(self):
        """built_at is the cache key: a write must invalidate cached answers."""
        m = self.merged()
        assert m["built_at"] == "new" and m["embed_model"] == "new"

    def test_first_ever_write_uses_the_new_meta_as_is(self):
        assert _merge_index_meta({}, self.ADDED, chunks_added=15, total_chunks=15) == self.ADDED

    @pytest.mark.parametrize("label,expected", [
        ("structure", {"structure"}),
        ("mixed (a+b)", {"a", "b"}),
        (None, set()),
        ("", set()),
    ])
    def test_strategies_in(self, label, expected):
        assert _strategies_in(label) == expected


def test_removing_a_document_recounts_docs(uploaded):
    """`docs` drifted upwards because delete only recounted chunks."""
    before = index_meta()["docs"]
    add_documents([uploaded], delete_after=False)
    assert index_meta()["docs"] == before + 1
    remove_documents([uploaded.name])
    assert index_meta()["docs"] == before
