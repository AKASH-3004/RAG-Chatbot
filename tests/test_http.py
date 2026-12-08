"""Characterization tests for the HTTP response contract.

The contract is what clients code against, so these pin the shape, and — more importantly — that
an unexpected failure never leaks internals while still being traceable through a request id.
"""
import pytest
from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient
from pydantic import BaseModel

from rag import http


class Body(BaseModel):
    name: str
    count: int


@pytest.fixture
def client() -> TestClient:
    app = FastAPI()
    http.install(app, unexpected_handlers={ValueError: 400})

    @app.get("/ok")
    def ok(request: Request):
        return http.success({"value": 42}, request)

    @app.post("/echo")
    def echo(body: Body, request: Request):
        return http.success(body.model_dump(), request)

    @app.get("/domain")
    def domain():
        raise ValueError("pick one of: a, b, c")

    @app.get("/missing")
    def missing():
        raise HTTPException(404, "No such document")

    @app.get("/boom")
    def boom():
        raise RuntimeError("DB password is hunter2 at 10.0.0.5")

    # raise_server_exceptions=False: let the handler produce the response, as in production
    return TestClient(app, raise_server_exceptions=False)


class TestSuccess:
    def test_envelope_shape(self, client):
        body = client.get("/ok").json()
        assert body["ok"] is True
        assert body["data"] == {"value": 42}
        assert set(body["meta"]) == {"request_id", "duration_ms"}

    def test_request_id_is_in_the_header_too(self, client):
        response = client.get("/ok")
        assert response.headers[http.REQUEST_ID_HEADER] == response.json()["meta"]["request_id"]

    def test_an_upstream_request_id_is_kept(self, client):
        """One id should follow a request across services, so an incoming one is not replaced."""
        body = client.get("/ok", headers={http.REQUEST_ID_HEADER: "trace-abc"}).json()
        assert body["meta"]["request_id"] == "trace-abc"

    def test_each_request_gets_its_own_id(self, client):
        assert client.get("/ok").json()["meta"]["request_id"] != client.get("/ok").json()["meta"]["request_id"]


class TestErrors:
    def test_validation_reports_every_bad_field_at_once(self, client):
        body = client.post("/echo", json={"count": "not a number"}).json()
        assert body["ok"] is False
        assert body["error"]["type"] == "validation_error"
        assert body["error"]["status"] == 422
        assert {e["field"] for e in body["error"]["errors"]} == {"name", "count"}

    def test_domain_error_becomes_a_client_error_with_its_message(self, client):
        response = client.get("/domain")
        assert response.status_code == 400
        assert response.json()["error"]["detail"] == "pick one of: a, b, c"

    def test_http_exception_keeps_its_status_and_detail(self, client):
        body = client.get("/missing").json()
        assert (body["error"]["status"], body["error"]["type"]) == (404, "not_found")
        assert body["error"]["detail"] == "No such document"

    def test_errors_carry_a_request_id(self, client):
        assert client.get("/missing").json()["error"]["request_id"]


class TestUnexpectedFailures:
    def test_returns_500_in_the_same_envelope(self, client):
        response = client.get("/boom")
        assert response.status_code == 500
        assert response.json()["ok"] is False

    def test_never_leaks_internals(self, client):
        """A traceback belongs in the log, not in a response: it can carry credentials and hosts."""
        body = client.get("/boom").text
        for secret in ("hunter2", "10.0.0.5", "RuntimeError", "Traceback"):
            assert secret not in body

    def test_still_traceable_through_the_request_id(self, client):
        body = client.get("/boom").json()
        assert body["error"]["request_id"] in body["error"]["detail"]


# ---------------------------------------------------------------- browser hardening
#
# These headers constrain a *browser* and nothing else. A test that asserts they are present is
# worth having anyway: they are the kind of thing that is silently dropped in a refactor, and
# their absence is invisible until someone goes looking.


class TestSecurityHeaders:
    @pytest.fixture
    def app(self):
        app = FastAPI()
        http.install(app)

        @app.get("/thing")
        def thing(request: Request):
            return http.success({"ok": 1}, request)

        return TestClient(app)

    @pytest.mark.parametrize("header,expected", [
        ("X-Content-Type-Options", "nosniff"),
        ("X-Frame-Options", "DENY"),
        ("Referrer-Policy", "no-referrer"),
    ])
    def test_every_response_carries_them(self, app, header, expected):
        assert app.get("/thing").headers[header] == expected

    def test_the_csp_forbids_everything(self, app):
        """A JSON API renders nothing, so the strictest policy is also the correct one."""
        csp = app.get("/thing").headers["Content-Security-Policy"]
        assert "default-src 'none'" in csp and "frame-ancestors 'none'" in csp

    def test_errors_are_hardened_too(self, app):
        """An error response is still a response a browser will handle."""
        assert app.get("/missing").headers["X-Content-Type-Options"] == "nosniff"

    def test_hsts_is_not_sent_over_plain_http(self, app):
        """It would do nothing on HTTP, and a browser that honoured it would pin localhost."""
        assert "Strict-Transport-Security" not in app.get("/thing").headers

    def test_hsts_is_sent_over_https(self, app):
        response = app.get("https://testserver/thing")
        assert "max-age=" in response.headers["Strict-Transport-Security"]

    def test_they_can_be_turned_off(self):
        app = FastAPI()
        http.install(app, security_headers=False)

        @app.get("/thing")
        def thing(request: Request):
            return http.success({"ok": 1}, request)

        assert "X-Frame-Options" not in TestClient(app).get("/thing").headers


class TestCors:
    def _app(self, origins):
        app = FastAPI()
        http.install(app, cors_origins=origins)

        @app.get("/thing")
        def thing(request: Request):
            return http.success({"ok": 1}, request)

        return TestClient(app)

    def test_no_origins_means_no_cors_headers(self):
        """The right default for an API with no cross-origin browser client."""
        response = self._app([]).get("/thing", headers={"Origin": "https://anything.test"})
        assert "access-control-allow-origin" not in response.headers

    def test_an_allowed_origin_is_echoed(self):
        response = self._app(["https://ui.test"]).get("/thing", headers={"Origin": "https://ui.test"})
        assert response.headers["access-control-allow-origin"] == "https://ui.test"

    def test_an_unlisted_origin_is_not_allowed(self):
        response = self._app(["https://ui.test"]).get("/thing",
                                                      headers={"Origin": "https://evil.test"})
        assert "access-control-allow-origin" not in response.headers

    def test_credentials_are_never_allowed(self):
        """Credentials plus a loose origin list is how a CSRF hole is built."""
        response = self._app(["https://ui.test"]).get("/thing", headers={"Origin": "https://ui.test"})
        assert "access-control-allow-credentials" not in response.headers

    def test_a_client_can_read_its_request_id_and_budget(self):
        """Without expose_headers a browser cannot see them, so a user cannot quote an id."""
        exposed = self._app(["https://ui.test"]).get(
            "/thing", headers={"Origin": "https://ui.test"}).headers["access-control-expose-headers"]
        assert "X-Request-Id" in exposed and "RateLimit-Remaining" in exposed

    def test_preflight_names_its_methods(self):
        response = self._app(["https://ui.test"]).options(
            "/thing", headers={"Origin": "https://ui.test",
                               "Access-Control-Request-Method": "POST"})
        assert response.status_code == 200
        assert "POST" in response.headers["access-control-allow-methods"]
