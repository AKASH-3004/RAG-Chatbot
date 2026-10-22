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
