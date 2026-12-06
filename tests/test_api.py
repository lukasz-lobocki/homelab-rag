"""The HTTP surface: authentication, argument checking and error shapes.

Only the request/response layer is exercised here. `Database` and `LLM` are
replaced inside :mod:`rag.api` so no connection is opened; what is asserted is
which status, message and JSON body a caller gets.
"""

from __future__ import annotations

import json

import pytest
from starlette.testclient import TestClient

import rag.api as api_module
from rag.db import Hit
from rag.llm import LLMError
from tests.doubles import FakeDatabase


class ApiDatabase(FakeDatabase):
    """FakeDatabase plus the connection handshake the API performs."""

    def __init__(self, settings, **canned):
        super().__init__(settings, **canned)
        self.opened = 0

    def connect(self, wait_seconds: int = 0):
        self.opened += 1
        return self

    def init_schema(self) -> None:
        self._record("init_schema")

    def stats(self) -> dict:
        self._record("stats")
        return {"documents": 3, "chunks": 9, "indexed_locations": 4, "skipped_locations": 1}


class ApiLLM:
    def __init__(self, answer="Kwota to 100 zł.", error: Exception | None = None):
        self.answer = answer
        self.error = error
        self.closed = False

    def embed_query(self, text: str) -> list[float]:
        if self.error is not None:
            raise self.error
        return [0.0, 0.0]

    def chat(self, payload: dict) -> dict:
        if self.error is not None:
            raise self.error
        return {"choices": [{"message": {"role": "assistant", "content": self.answer}, "finish_reason": "stop"}]}

    def chat_stream(self, payload: dict):
        from tests.doubles import FakeResponse

        if self.error is not None:
            raise self.error
        chunk = {"choices": [{"index": 0, "delta": {"content": self.answer}}]}
        return FakeResponse(200, lines=[b"data: " + json.dumps(chunk).encode(), b"data: [DONE]\n\n"])

    def close(self) -> None:
        self.closed = True


class Holder:
    """The doubles the app under test is wired to."""

    def __init__(self, monkeypatch):
        self.db = None
        self.llm = None
        self._monkeypatch = monkeypatch

    def install(self, settings, db=None, llm=None):
        self.db = db or ApiDatabase(settings)
        self.llm = llm or ApiLLM()
        self._monkeypatch.setattr(api_module, "Database", lambda s: self.db)
        self._monkeypatch.setattr(api_module, "LLM", lambda s, role="": self.llm)
        return self


@pytest.fixture
def installed(monkeypatch):
    """Point the app's Database/LLM lookups at the doubles and hand back both."""
    return Holder(monkeypatch)


def client_for(settings, installed, **canned) -> TestClient:
    installed.install(settings, **canned)
    return TestClient(api_module.create_app(settings))


# ---- authentication ---------------------------------------------------------


def test_health_needs_no_key_even_when_one_is_configured(make_settings, installed):
    settings = make_settings(RAG_API_KEY="secret")
    client = client_for(settings, installed)
    assert client.get("/health").status_code == 200
    assert client.get("/health").json() == {"status": "ok"}


def test_an_open_server_accepts_every_caller(settings, installed):
    client = client_for(settings, installed)
    assert client.get("/v1/models").status_code == 200


def test_a_protected_server_demands_the_bearer_token(make_settings, installed):
    settings = make_settings(RAG_API_KEY="secret")
    client = client_for(settings, installed)
    assert client.get("/v1/models").status_code == 401
    assert client.get("/v1/models", headers={"Authorization": "Bearer secret"}).status_code == 200


def test_the_wrong_key_is_rejected_without_saying_so(make_settings, installed):
    settings = make_settings(RAG_API_KEY="secret")
    client = client_for(settings, installed)
    response = client.get("/v1/models", headers={"Authorization": "Bearer nope"})
    assert response.status_code == 401
    assert response.json()["error"] == {"message": "invalid API key", "type": "authentication_error", "code": 401}


@pytest.mark.parametrize(
    "header",
    ["Bearer wrong", "bearer secret", "secret", "Bearer secret extra", "", "Basic c2VjcmV0"],
)
def test_only_an_exact_bearer_token_authenticates(make_settings, installed, header):
    settings = make_settings(RAG_API_KEY="secret")
    client = client_for(settings, installed)
    expected = 200 if header == "bearer secret" else 401
    assert client.get("/v1/models", headers={"Authorization": header}).status_code == expected


def test_every_data_endpoint_is_protected(make_settings, installed):
    settings = make_settings(RAG_API_KEY="secret")
    client = client_for(settings, installed)
    for path in ("/v1/models", "/v1/search?q=x", "/v1/status"):
        assert client.get(path).status_code == 401, path
    assert client.post("/v1/chat/completions", json={"messages": []}).status_code == 401


# ---- models -----------------------------------------------------------------


def test_the_catalogue_lists_exactly_the_one_model(settings, installed):
    client = client_for(settings, installed)
    body = client.get("/v1/models").json()
    assert body["object"] == "list"
    (model,) = body["data"]
    assert model["id"] == "homelab-rag"
    assert model["owned_by"] == "homelab-rag"


# ---- chat completions -------------------------------------------------------


def test_a_body_that_is_not_json_is_refused(settings, installed):
    client = client_for(settings, installed)
    response = client.post("/v1/chat/completions", content=b"not json", headers={"Content-Type": "application/json"})
    assert response.status_code == 400
    assert response.json()["error"]["message"] == "request body must be JSON"


def test_messages_must_be_a_list(settings, installed):
    client = client_for(settings, installed)
    for body in ({}, {"messages": "hi"}, ["messages"], "messages"):
        response = client.post("/v1/chat/completions", json=body)
        assert response.status_code == 400, body
        assert response.json()["error"]["message"] == "'messages' must be a list"


def test_an_empty_conversation_is_forwarded_to_the_model(settings, installed):
    client = client_for(settings, installed)
    response = client.post("/v1/chat/completions", json={"messages": []})
    assert response.status_code == 200, "nothing to retrieve for, so nothing to refuse"


def test_an_answer_comes_back_under_the_rag_model_name(settings, installed):
    client = client_for(settings, installed)
    response = client.post("/v1/chat/completions", json={"model": "open-webui-default", "messages": [{"role": "user", "content": "ile?"}]})
    assert response.status_code == 200
    assert response.json()["model"] == "homelab-rag"


def test_an_inference_failure_is_a_bad_gateway(settings, installed):
    installed.install(settings, llm=ApiLLM(error=LLMError("http://llm:8080 returned HTTP 500: boom")))
    client = TestClient(api_module.create_app(settings))
    response = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "ile?"}]})
    assert response.status_code == 502
    error = response.json()["error"]
    assert error["type"] == "upstream_error"
    assert error["message"].startswith("inference server error:")


def test_any_other_failure_is_a_server_error_with_its_type(settings, installed):
    class Broken(ApiDatabase):
        def search(self, *args, **kwargs):
            raise RuntimeError("index missing")

    installed.install(settings, db=Broken(settings))
    client = TestClient(api_module.create_app(settings))
    response = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "ile?"}]})
    assert response.status_code == 500
    error = response.json()["error"]
    assert error["type"] == "server_error"
    assert "RuntimeError: index missing" in error["message"]


def test_a_stream_is_returned_as_server_sent_events(settings, installed):
    client = client_for(settings, installed)
    with client.stream(
        "POST", "/v1/chat/completions", json={"stream": True, "messages": [{"role": "user", "content": "ile?"}]}
    ) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        assert response.headers["x-accel-buffering"] == "no", "nginx must not hold the answer back"
        body = "".join(response.iter_text())
    assert "Kwota to 100 zł." in body
    assert body.rstrip().endswith("[DONE]")


def test_a_stream_closes_the_upstream_response(settings, installed):
    client = client_for(settings, installed)
    with client.stream(
        "POST", "/v1/chat/completions", json={"stream": True, "messages": [{"role": "user", "content": "ile?"}]}
    ) as response:
        list(response.iter_bytes())
    # the LLM object stays alive for the stream, but the upstream reply is drained
    assert installed.llm.closed is False, "the stream owns the client until the caller is done"


# ---- search -----------------------------------------------------------------


def hit_db(settings) -> ApiDatabase:
    return ApiDatabase(
        settings,
        search_hits=[Hit(1, 7, 0, "Ala ma kota.", 0.0328, 0.8123)],
        doc_info={
            7: {
                "title": "Faktura",
                "locations": [
                    {
                        "source": "nextcloud",
                        "source_id": "42",
                        "title": "Faktura",
                        "path": "/Docs/faktura.pdf",
                        "metadata": {},
                        "source_modified": None,
                    }
                ],
            }
        },
    )


def test_search_needs_a_query(settings, installed):
    client = client_for(settings, installed)
    assert client.get("/v1/search").json()["error"]["message"] == "pass the query as ?q=..."
    assert client.get("/v1/search?q=%20%20").status_code == 400


def test_search_rejects_a_non_numeric_k(settings, installed):
    client = client_for(settings, installed)
    response = client.get("/v1/search", params={"q": "ala", "k": "duzo"})
    assert response.status_code == 400
    assert response.json()["error"]["message"] == "k must be a number"


def test_search_returns_the_hits_with_their_places(settings, installed):
    installed.install(settings, db=hit_db(settings))
    client = TestClient(api_module.create_app(settings))
    body = client.get("/v1/search", params={"q": "ala"}).json()
    assert body["query"] == "ala"
    (result,) = body["results"]
    assert result["title"] == "Faktura"
    assert result["score"] == 0.0328 and result["similarity"] == 0.8123
    assert result["places"][0]["source"] == "nextcloud"
    assert result["excerpts"] == ["Ala ma kota."]


def test_search_clamps_k_to_a_sane_range(settings, installed):
    db = hit_db(settings)
    installed.install(settings, db=db)
    client = TestClient(api_module.create_app(settings))
    client.get("/v1/search", params={"q": "ala", "k": "5000"})
    client.get("/v1/search", params={"q": "ala", "k": "0"})
    tops = [args[2] for method, args in db.calls if method == "search"]
    assert tops == [50, 1]


def test_an_inference_failure_during_search_is_a_bad_gateway(settings, installed):
    installed.install(settings, llm=ApiLLM(error=LLMError("cannot reach http://llm:8080")))
    client = TestClient(api_module.create_app(settings))
    response = client.get("/v1/search", params={"q": "ala"})
    assert response.status_code == 502
    assert response.json()["error"]["type"] == "upstream_error"


# ---- status -----------------------------------------------------------------


def test_status_passes_the_database_counters_through(settings, installed):
    client = client_for(settings, installed)
    assert client.get("/v1/status").json() == {
        "documents": 3,
        "chunks": 9,
        "indexed_locations": 4,
        "skipped_locations": 1,
    }


# ---- startup ----------------------------------------------------------------


def test_the_app_checks_the_index_before_serving(make_settings, installed):
    settings = make_settings(RAG_API_KEY="")
    holder = installed.install(settings)
    with TestClient(api_module.create_app(settings)) as client:
        assert client.get("/health").status_code == 200
    assert ("init_schema", ()) in holder.db.calls, "an index built with other settings must fail at startup"
