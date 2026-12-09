"""Characterization tests for the conversational part of the HTTP API.

The first tests in this project to drive the real `api.py` rather than a synthetic app, because
what needs pinning here is the *contract*: a client sends a `session_id` back and expects its
conversation, and two ids that reach a database need rejecting at the edge.

The pipeline is stubbed. These are tests of the API's behaviour — validation, status codes, the
envelope, what gets passed to `answer()` — not of retrieval, which the golden sets measure.
"""
from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient

from rag import facts, memory
from rag.facts import Fact
from rag.pipeline import RagResult
from rag.settings import RagSettings

# Two fixed times so a validity window is readable in an assertion rather than computed
_T0 = datetime(2026, 1, 1, tzinfo=UTC)
_T1 = datetime(2026, 6, 1, tzinfo=UTC)


@pytest.fixture
def calls() -> list[dict]:
    """What the API passed to `answer()`, so a test can assert on it."""
    return []


@pytest.fixture
def client(monkeypatch, calls) -> TestClient:
    import api

    def fake_answer(question, settings=None, generate_answer=True, log_trace=True,
                    session_id=None, user_id=None, request_id=None):
        calls.append({"question": question, "settings": settings, "session_id": session_id,
                      "user_id": user_id, "request_id": request_id})
        result = RagResult(question, "an answer", [], settings or RagSettings())
        result.timings_s = {"total_s": 0.0}
        result.citations = {"cited": [], "invalid": []}
        result.session_id = session_id
        result.memory = {"turns_used": 0, "resumed": False} if session_id else {}
        result.request_id = request_id
        return result

    monkeypatch.setattr(api, "answer", fake_answer)
    # warm_up runs in the lifespan and would load every model
    monkeypatch.setattr(api, "warm_up", lambda *a, **k: {})
    return TestClient(api.app, raise_server_exceptions=False)


class TestSessionPlumbing:
    def test_no_session_id_stays_stateless(self, client, calls):
        """The path every caller took before memory existed must be unchanged."""
        body = client.post("/ask", json={"question": "What is the refund window?"}).json()
        assert body["data"]["session_id"] is None
        assert body["data"]["memory"] == {}
        assert calls[0]["session_id"] is None and calls[0]["settings"].memory is False

    def test_a_session_id_turns_memory_on_for_that_request(self, client, calls):
        """MEMORY_ENABLED is 0 by default, so sending an id has to enable it — a client that asks
        for a conversation and silently gets none is the worst of the three outcomes."""
        client.post("/ask", json={"question": "and theirs?", "session_id": "abc123"})
        assert calls[0]["settings"].memory is True
        assert calls[0]["session_id"] == "abc123"

    def test_an_explicit_setting_still_beats_the_session_id(self, client, calls):
        """`settings.memory: false` is a deliberate override, so it wins over the id's implication."""
        client.post("/ask", json={"question": "q", "session_id": "abc123",
                                  "settings": {"memory": False}})
        assert calls[0]["settings"].memory is False

    def test_memory_on_without_an_id_mints_one(self, client, calls):
        """The server mints ids, never the client: a client-chosen "test" would collide."""
        body = client.post("/ask", json={"question": "q", "settings": {"memory": True}}).json()
        minted = body["data"]["session_id"]
        assert memory.valid_session_id(minted)
        assert calls[0]["session_id"] == minted

    def test_the_user_id_reaches_the_pipeline(self, client, calls):
        client.post("/ask", json={"question": "q", "session_id": "s1", "user_id": "akash"})
        assert calls[0]["user_id"] == "akash"

    def test_retrieve_carries_a_session_too(self, client, calls):
        """Retrieval-only is how the evals and the UI's cheap mode run; memory must work there."""
        body = client.post("/retrieve", json={"question": "q", "session_id": "s1"}).json()
        assert body["data"]["session_id"] == "s1"
        assert calls[0]["session_id"] == "s1"


class TestIdValidation:
    """Both ids become a Postgres key and a Redis key, so they are rejected at the edge."""

    @pytest.mark.parametrize("bad", [
        "has spaces", "semi;colon", "quote'", "../../etc/passwd", "drop table turns",
        "x" * 129, "",
    ])
    def test_a_malformed_session_id_is_422(self, client, bad):
        response = client.post("/ask", json={"question": "q", "session_id": bad})
        assert response.status_code == 422

    def test_a_malformed_user_id_is_422(self, client):
        assert client.post("/ask", json={"question": "q", "user_id": "a b"}).status_code == 422

    def test_every_validation_error_is_reported_at_once(self, client):
        """API rule: report all of them, not the first — otherwise a client fixes one per round trip."""
        body = client.post("/ask", json={"question": "", "session_id": "bad id",
                                         "user_id": "also bad"}).json()
        assert len(body["error"]["errors"]) == 3

    def test_a_valid_id_with_every_allowed_character_is_accepted(self, client):
        assert client.post("/ask", json={"question": "q",
                                         "session_id": "aZ09-_"}).status_code == 200


class TestGetConversation:
    def test_the_turns_come_back_oldest_first(self, client, monkeypatch):
        monkeypatch.setattr(memory, "turns_of", lambda _s, **k: [
            memory.Turn(0, "first?", "a1", route="retrieval"),
            memory.Turn(1, "and its expiry?", "a2", rewritten="and the API's expiry?"),
        ])
        data = client.get("/conversations/s1").json()["data"]
        assert [t["turn_index"] for t in data["turns"]] == [0, 1]
        assert data["turns"][1]["rewritten"] == "and the API's expiry?"
        assert data["session_id"] == "s1"

    def test_an_unknown_conversation_is_404(self, client, monkeypatch):
        """Unlike /ask, where an unknown id starts fresh: asking *for* a conversation that is not
        there has no sensible empty answer."""
        monkeypatch.setattr(memory, "turns_of", lambda _s, **k: [])
        assert client.get("/conversations/doesnotexist").status_code == 404

    def test_a_malformed_id_is_422_not_404(self, client, monkeypatch):
        """The distinction matters: 404 says "ask again later", 422 says "fix your request"."""
        monkeypatch.setattr(memory, "turns_of",
                            lambda _s, **k: pytest.fail("a malformed id must not reach a query"))
        assert client.get("/conversations/bad%20id").status_code == 422


class TestDeleteConversation:
    def test_deleting_reports_that_something_was_there(self, client, monkeypatch):
        monkeypatch.setattr(memory, "clear", lambda _s: True)
        body = client.delete("/conversations/s1").json()
        assert body["data"] == {"session_id": "s1", "deleted": True}

    def test_deleting_twice_is_not_an_error(self, client, monkeypatch):
        """Idempotent on purpose (API rule): a retried delete must not fail."""
        monkeypatch.setattr(memory, "clear", lambda _s: False)
        response = client.delete("/conversations/s1")
        assert response.status_code == 200
        assert response.json()["data"]["deleted"] is False

    def test_a_malformed_id_is_422(self, client, monkeypatch):
        monkeypatch.setattr(memory, "clear",
                            lambda _s: pytest.fail("a malformed id must not reach a query"))
        assert client.delete("/conversations/bad%20id").status_code == 422


class TestEnvelope:
    """Every route returns the one shape, so a client writes one parser."""

    def test_a_conversation_is_wrapped_like_everything_else(self, client, monkeypatch):
        monkeypatch.setattr(memory, "turns_of", lambda _s, **k: [memory.Turn(0, "q", "a")])
        body = client.get("/conversations/s1").json()
        assert body["ok"] is True
        assert set(body) == {"ok", "data", "meta"}
        assert body["meta"]["request_id"]

    def test_a_404_carries_a_request_id_too(self, client, monkeypatch):
        """On a failure the id lives in `error`, not `meta` — the RFC 9457 problem object holds the
        details. The guarantee that matters is that the body's id matches the header's, so one id
        correlates the client's report with the server's logs either way.
        """
        monkeypatch.setattr(memory, "turns_of", lambda _s, **k: [])
        response = client.get("/conversations/nope")
        body = response.json()
        assert body["ok"] is False and body["error"]["type"] == "not_found"
        assert body["error"]["request_id"] == response.headers["X-Request-Id"]


class TestGetUserFacts:
    """The "what do you know about me?" endpoint. What it must show is wider than what a prompt
    gets, so the tests are about the *difference* between the two."""

    def test_superseded_facts_are_shown_with_their_window(self, client, monkeypatch):
        """A fact that stopped being true is still stored about someone. A view that returned only
        the live ones would answer the privacy question dishonestly."""
        monkeypatch.setattr(facts, "all_of", lambda _u, **k: [
            Fact("works in Pune", "context", valid_from=_T1),
            Fact("works in Delhi", "context", valid_from=_T0, valid_to=_T1),
        ])
        data = client.get("/users/akash/facts").json()["data"]
        assert [f["live"] for f in data["facts"]] == [True, False]
        assert data["facts"][1]["valid_to"] is not None
        assert data["live_count"] == 1

    def test_all_of_is_used_not_live(self, client, monkeypatch):
        """The distinction is the endpoint: `live` is capped at MEMORY_MAX_FACTS and feeds prompts,
        `all_of` answers the question being asked here."""
        monkeypatch.setattr(facts, "live",
                            lambda *a, **k: pytest.fail("this view must not use the prompt's list"))
        monkeypatch.setattr(facts, "all_of", lambda _u, **k: [])
        assert client.get("/users/akash/facts").status_code == 200

    def test_provenance_survives_a_deleted_conversation(self, client, monkeypatch):
        """The FK is ON DELETE SET NULL, so a fact outlives its source. Null must serialise rather
        than break the response model."""
        monkeypatch.setattr(facts, "all_of",
                            lambda _u, **k: [Fact("prefers short answers", "preference")])
        fact = client.get("/users/akash/facts").json()["data"]["facts"][0]
        assert fact["session_id"] is None and fact["turn_index"] is None

    def test_an_unknown_user_is_an_empty_200(self, client, monkeypatch):
        """Unlike a conversation, which 404s: a user with no facts yet and a user never seen are
        the same state, and there is no account to be absent."""
        monkeypatch.setattr(facts, "all_of", lambda _u, **k: [])
        body = client.get("/users/nobody/facts")
        assert body.status_code == 200
        assert body.json()["data"] == {"user_id": "nobody", "facts": [], "live_count": 0}

    def test_a_malformed_id_is_422_and_never_reaches_a_query(self, client, monkeypatch):
        monkeypatch.setattr(facts, "all_of",
                            lambda _u, **k: pytest.fail("a malformed id must not reach a query"))
        assert client.get("/users/bad%20id/facts").status_code == 422
        assert client.get(f"/users/{'a' * 129}/facts").status_code == 422

    def test_a_database_failure_leaks_nothing(self, client, monkeypatch):
        """`all_of` raises rather than degrading (an empty list would be a false answer to "what do
        you know about me?"), so this endpoint is the one that has to shape the failure."""
        def boom(*a, **k):
            raise RuntimeError('connection to server at "10.0.0.9", port 5432 failed: '
                               'password authentication failed for user "rag"')

        monkeypatch.setattr(facts, "all_of", boom)
        response = client.get("/users/akash/facts")
        assert response.status_code == 500
        for internal in ("10.0.0.9", "5432", "password", "Traceback"):
            assert internal not in response.text
        assert response.json()["error"]["request_id"]


class TestDeleteUserFacts:
    def test_the_count_comes_back_so_erasure_is_visible(self, client, monkeypatch):
        """"Forgotten" alone cannot be told apart from "there was nothing there"."""
        monkeypatch.setattr(facts, "forget", lambda _u: 3)
        body = client.delete("/users/akash/facts").json()
        assert body["data"] == {"user_id": "akash", "deleted": 3}

    def test_deleting_twice_is_not_an_error(self, client, monkeypatch):
        monkeypatch.setattr(facts, "forget", lambda _u: 0)
        response = client.delete("/users/akash/facts")
        assert response.status_code == 200
        assert response.json()["data"]["deleted"] == 0

    def test_a_malformed_id_is_422(self, client, monkeypatch):
        monkeypatch.setattr(facts, "forget",
                            lambda _u: pytest.fail("a malformed id must not reach a query"))
        assert client.delete("/users/bad%20id/facts").status_code == 422

    def test_conversations_are_not_touched(self, client, monkeypatch):
        """Erasing facts is not erasing the turns they came from — those are a separate endpoint,
        and a fact can be re-learned from a conversation still stored."""
        monkeypatch.setattr(facts, "forget", lambda _u: 2)
        monkeypatch.setattr(memory, "clear", lambda _s: pytest.fail("must not delete a conversation"))
        assert client.delete("/users/akash/facts").status_code == 200
