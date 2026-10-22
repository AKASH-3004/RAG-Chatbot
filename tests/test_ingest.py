"""Characterization tests for incremental ingestion.

Two behaviours matter beyond "it works": adding one document must not disturb the rest of the
corpus, and a source file is only deleted once its chunks are committed — a failed ingest that
ate the upload would be unrecoverable.
"""
import pytest

from rag.ingest import IngestOptions, add_documents, remove_documents
from rag.store import get_store

pytestmark = pytest.mark.skipif(not get_store().sources(), reason="no index built")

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
