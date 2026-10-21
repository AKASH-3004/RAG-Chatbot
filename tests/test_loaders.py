"""Characterization tests for document loading.

Column detection matters more than it looks: reading a two-column page across the columns puts
text under the wrong heading, and the model then answers confidently from a context that is
internally wrong — faithfulness cannot catch that, only a correctness check can.
"""
from pathlib import Path

import pytest

from rag.loaders import _normalise_column_page, _strip_repeated_lines, is_multi_column

PDF = Path("data/raw/acmecart_api_handbook.pdf")


class TestStripRepeatedLines:
    def test_removes_lines_present_on_most_pages(self):
        bodies = ["intro text", "status codes", "release notes", "appendix"]
        pages = [f"Header\n{b}\nPage {i}" for i, b in enumerate(bodies, 1)]
        out = _strip_repeated_lines(pages)
        assert all("Header" not in p for p in out)
        assert all(b in page for b, page in zip(bodies, out, strict=True))

    def test_page_numbers_count_as_the_same_line(self):
        """Digits are normalised, so "Page 1" and "Page 2" are recognised as one repeated line."""
        pages = [f"{b}\nPage {i}" for i, b in enumerate(["alpha", "beta", "gamma", "delta"], 1)]
        assert all("Page" not in p for p in _strip_repeated_lines(pages))

    def test_body_lines_that_differ_only_by_a_number_are_also_stripped(self):
        """A known limitation: normalising digits means "Item 1"/"Item 2" look like one line.
        Harmless for headers and footers, which is what this is for."""
        pages = [f"Item {i}" for i in range(1, 5)]
        assert _strip_repeated_lines(pages) == ["", "", "", ""]

    def test_keeps_lines_that_appear_on_few_pages(self):
        pages = ["Header\nunique a", "Header\nunique b", "Header\nunique c", "odd one out"]
        assert "odd one out" in "\n".join(_strip_repeated_lines(pages))

    def test_too_few_pages_to_judge(self):
        pages = ["Header\na", "Header\nb"]
        assert _strip_repeated_lines(pages) == pages


class TestNormaliseColumnPage:
    def test_strips_underline_tags(self):
        assert "<u>" not in _normalise_column_page("<u>AcmeCart Inc.</u>\n\nbody")

    def test_rejoins_hard_wrapped_prose(self):
        text = "Added cursor-based pagination to all\nlist endpoints and deprecated\noffset pagination."
        assert _normalise_column_page(text) == \
            "Added cursor-based pagination to all list endpoints and deprecated offset pagination."

    def test_keeps_paragraph_breaks(self):
        assert _normalise_column_page("first para\n\nsecond para") == "first para\n\nsecond para"

    def test_keeps_list_items_on_their_own_lines(self):
        assert _normalise_column_page("- one\n- two") == "- one\n- two"


@pytest.mark.skipif(not PDF.exists(), reason="sample PDF not generated")
class TestColumnDetection:
    def test_detects_only_the_two_column_page(self):
        import pymupdf

        doc = pymupdf.open(PDF)
        # The sample handbook is single-column except for the release-notes page (page 3)
        assert [i for i, page in enumerate(doc) if is_multi_column(page)] == [2]
