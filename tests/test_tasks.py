"""Characterization tests for background ingestion.

The download path takes URLs from a caller, so its job is to refuse things: oversized bodies,
unsupported types, and names that try to escape the download directory.
"""

import httpx
import pytest

from rag import config
from rag.tasks import _download, _options, safe_filename


class TestSafeFilename:
    def test_takes_the_basename(self):
        assert safe_filename("https://example.com/docs/report.pdf") == "report.pdf"

    def test_percent_encoding_is_decoded(self):
        assert safe_filename("https://example.com/My%20Report.docx") == "My Report.docx"

    @pytest.mark.parametrize("url", [
        "https://example.com/a/../../etc/passwd",
        "https://example.com/..%2F..%2Fetc%2Fpasswd",
    ])
    def test_cannot_escape_its_directory(self, url):
        """The name becomes the document's `source`, so it must stay a plain filename."""
        name = safe_filename(url)
        assert "/" not in name and "\\" not in name and ".." not in name

    def test_leading_dots_are_stripped(self):
        assert safe_filename("https://example.com/.hidden.md") == "hidden.md"

    def test_a_url_with_no_filename_still_yields_one(self):
        assert safe_filename("https://example.com/") == "document"

    def test_absurdly_long_names_are_truncated(self):
        assert len(safe_filename("https://example.com/" + "a" * 500 + ".md")) <= 120


def client(handler) -> httpx.Client:
    """An httpx client backed by a stub, so these tests need no network or server."""
    return httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True)


def serve(body: bytes, *, status: int = 200, declared: int | None = None):
    def handler(request):
        length = len(body) if declared is None else declared
        return httpx.Response(status, content=body, headers={"content-length": str(length)})
    return handler


class TestDownload:
    def test_saves_a_supported_document(self, tmp_path):
        with client(serve(b"# Doc\n\nBody.\n")) as c:
            path = _download(c, "https://example.com/doc.md", tmp_path)
        assert path.parent == tmp_path and path.read_text().startswith("# Doc")

    def test_an_http_error_is_raised(self, tmp_path):
        with client(serve(b"", status=404)) as c, pytest.raises(httpx.HTTPStatusError):
            _download(c, "https://example.com/missing.md", tmp_path)

    def test_unsupported_type_is_refused(self, tmp_path):
        with client(serve(b"MZ")) as c, pytest.raises(ValueError, match="Unsupported file type"):
            _download(c, "https://example.com/tool.exe", tmp_path)

    def test_an_oversized_body_is_refused_even_when_the_header_lies(self, tmp_path):
        """Content-Length is a claim: the bytes actually arriving are what count."""
        body = b"x" * (config.MAX_UPLOAD_BYTES + 1024)
        with client(serve(body, declared=10)) as c, pytest.raises(ValueError, match="exceeded"):
            _download(c, "https://example.com/big.md", tmp_path)

    def test_a_declared_oversize_is_refused_before_downloading(self, tmp_path):
        with client(serve(b"small", declared=config.MAX_UPLOAD_BYTES + 1)) as c, \
             pytest.raises(ValueError, match="exceeds"):
            _download(c, "https://example.com/claimed-big.md", tmp_path)

    def test_an_empty_body_is_refused(self, tmp_path):
        with client(serve(b"")) as c, pytest.raises(ValueError, match="empty"):
            _download(c, "https://example.com/empty.md", tmp_path)


class TestOptions:
    def test_rebuilds_from_json(self):
        assert _options({"chunking": "fixed_words", "size": 123}).size == 123

    def test_unknown_keys_are_ignored(self):
        """A task argument is a message from a queue; it may not match this version of the code."""
        assert _options({"chunking": "structure", "from_a_newer_version": True}).chunking == "structure"

    def test_none_gives_defaults(self):
        assert _options(None).chunking == config.CHUNKING
