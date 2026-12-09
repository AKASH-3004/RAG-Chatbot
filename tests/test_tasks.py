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
        with client(serve(b"MZ")) as c, pytest.raises(ValueError, match="not supported"):
            _download(c, "https://example.com/tool.exe", tmp_path)

    def test_an_oversized_body_is_refused_even_when_the_header_lies(self, tmp_path):
        """Content-Length is a claim: the bytes actually arriving are what count."""
        body = b"x" * (config.MAX_UPLOAD_BYTES + 1024)
        with client(serve(body, declared=10)) as c, pytest.raises(ValueError, match="over the"):
            _download(c, "https://example.com/big.md", tmp_path)

    def test_a_declared_oversize_is_refused_before_downloading(self, tmp_path):
        with client(serve(b"small", declared=config.MAX_UPLOAD_BYTES + 1)) as c, \
             pytest.raises(ValueError, match="over the"):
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


class TestSsrfGuard:
    """A bulk-URL job fetches a host the caller chose, so it must refuse private destinations."""

    @pytest.fixture(autouse=True)
    def _guard_on(self, monkeypatch):
        monkeypatch.setattr(config, "BLOCK_PRIVATE_DOWNLOAD_HOSTS", True)

    def _fake_dns(self, monkeypatch, mapping):
        """Make socket.getaddrinfo deterministic: host -> list of addresses, no real network."""
        import socket as _socket

        def getaddrinfo(host, *a, **k):
            if host not in mapping:
                raise _socket.gaierror(f"no fake record for {host}")
            return [(None, None, None, "", (addr, 0)) for addr in mapping[host]]

        monkeypatch.setattr("rag.tasks.socket.getaddrinfo", getaddrinfo)

    @pytest.mark.parametrize("addr", [
        "127.0.0.1",          # loopback
        "169.254.169.254",    # cloud metadata / link-local
        "10.0.0.5",           # RFC1918
        "192.168.1.1",        # RFC1918
        "172.16.9.9",         # RFC1918
        "0.0.0.0",            # unspecified
        "::1",                # loopback v6
        "fd00::1",            # unique-local v6
    ])
    def test_private_address_is_refused(self, monkeypatch, tmp_path, addr):
        self._fake_dns(monkeypatch, {"evil.test": [addr]})
        with client(serve(b"# Doc\n")) as c, \
             pytest.raises(ValueError, match="private network"):
            _download(c, "https://evil.test/doc.md", tmp_path)

    def test_public_address_is_allowed(self, monkeypatch, tmp_path):
        self._fake_dns(monkeypatch, {"good.test": ["8.8.8.8"]})
        with client(serve(b"# Doc\n\nBody.\n")) as c:
            path = _download(c, "https://good.test/doc.md", tmp_path)
        assert path.read_text().startswith("# Doc")

    def test_a_name_with_one_private_address_is_refused(self, monkeypatch, tmp_path):
        """A public A-record does not excuse a private one on the same name."""
        self._fake_dns(monkeypatch, {"mixed.test": ["8.8.8.8", "10.0.0.5"]})
        with client(serve(b"# Doc\n")) as c, \
             pytest.raises(ValueError, match="private network"):
            _download(c, "https://mixed.test/doc.md", tmp_path)

    def test_non_http_scheme_is_refused(self, monkeypatch, tmp_path):
        with client(serve(b"x")) as c, \
             pytest.raises(ValueError, match="scheme"):
            _download(c, "file:///etc/passwd", tmp_path)

    def test_unresolvable_host_is_reported_not_crashed(self, monkeypatch, tmp_path):
        self._fake_dns(monkeypatch, {})  # nothing resolves
        with client(serve(b"x")) as c, \
             pytest.raises(ValueError, match="could not be resolved"):
            _download(c, "https://nope.test/doc.md", tmp_path)

    def test_redirect_to_a_private_host_is_refused(self, monkeypatch, tmp_path):
        """The classic bypass: a public URL that 302s to the metadata endpoint."""
        self._fake_dns(monkeypatch, {"good.test": ["8.8.8.8"], "metadata.test": ["169.254.169.254"]})

        def handler(request):
            if request.url.host in ("good.test", "8.8.8.8"):
                return httpx.Response(302, headers={"location": "https://metadata.test/latest/meta-data/"})
            return httpx.Response(200, content=b"secret")

        with httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=False) as c, \
             pytest.raises(ValueError, match="private network"):
            _download(c, "https://good.test/doc.md", tmp_path)

    def test_a_redirect_loop_is_bounded(self, monkeypatch, tmp_path):
        self._fake_dns(monkeypatch, {"loop.test": ["8.8.8.8"]})

        def handler(request):
            return httpx.Response(302, headers={"location": "https://loop.test/again"})

        with httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=False) as c, \
             pytest.raises(ValueError, match="redirects more than"):
            _download(c, "https://loop.test/doc.md", tmp_path)

    def test_a_valid_redirect_to_a_public_host_is_followed(self, monkeypatch, tmp_path):
        self._fake_dns(monkeypatch, {"good.test": ["8.8.8.8"], "cdn.test": ["1.1.1.1"]})

        def handler(request):
            if request.url.host == "8.8.8.8":
                return httpx.Response(302, headers={"location": "https://cdn.test/real.md"})
            return httpx.Response(200, content=b"# Real\n\nBody.\n")

        with httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=False) as c:
            path = _download(c, "https://good.test/doc.md", tmp_path)
        # The filename comes from the ORIGINAL url, not the redirect target.
        assert path.name == "doc.md"
        assert path.read_text().startswith("# Real")

    def test_guard_can_be_disabled(self, monkeypatch, tmp_path):
        """A deployment with no internal network can opt out; private then fetches by name."""
        monkeypatch.setattr(config, "BLOCK_PRIVATE_DOWNLOAD_HOSTS", False)
        with client(serve(b"# Doc\n\nBody.\n")) as c:
            path = _download(c, "https://10.0.0.5/doc.md", tmp_path)
        assert path.read_text().startswith("# Doc")
