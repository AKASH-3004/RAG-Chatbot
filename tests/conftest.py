"""Shared test setup.

Rate limiting is off for every test unless a test asks for it. The limiter counts in Redis, which
is shared process-wide and run-to-run: left on, a suite that makes more than RATE_LIMIT_PER_MINUTE
requests starts failing partway through, and *which* tests fail depends on the order they ran in
and on what the last run left behind. That is the worst kind of failure — one that looks like a
bug in the code under test.

`tests/test_ratelimit.py` turns it back on deliberately, against a fake Redis.
"""
import pytest

from rag import config as rag_config


@pytest.fixture(autouse=True)
def _no_rate_limiting(request, monkeypatch):
    """Disable admission control unless the test module is the one that tests it."""
    if request.node.get_closest_marker("rate_limited"):
        return
    monkeypatch.setattr(rag_config, "RATE_LIMIT_ENABLED", False)


def pytest_configure(config):
    # pytest matches hook arguments by name, so this one must be `config` — hence the aliased
    # import above rather than a renamed parameter here.
    config.addinivalue_line(
        "markers", "rate_limited: let the rate limiter run for this test (see tests/conftest.py)")
