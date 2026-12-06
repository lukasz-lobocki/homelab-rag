"""The client for the OpenAI-compatible inference server."""

from __future__ import annotations

import pytest
import requests

from rag import __version__
from rag.llm import LLM, LLMError, vector_literal
from tests.doubles import FakeHTTP, FakeResponse


def embeddings_response(vectors: list[list[float]]) -> FakeResponse:
    return FakeResponse(
        200,
        {"data": [{"index": i, "embedding": v} for i, v in enumerate(vectors)]},
    )


# ---- pgvector literals ------------------------------------------------------


def test_vector_literal_uses_pgvector_text_format():
    assert vector_literal([1.0, 0.5, -0.25]) == "[1,0.5,-0.25]"


def test_vector_literal_is_compact_but_keeps_precision():
    literal = vector_literal([1 / 3, 1e-9])
    assert literal.startswith("[0.33333333,") and literal.endswith("]")
    assert " " not in literal


# ---- transport --------------------------------------------------------------


def test_requests_carry_the_bearer_token(make_settings):
    settings = make_settings(OPENAI_BASE_URL="http://infer:4000/v1/", OPENAI_API_KEY="secret", EMBED_DIM="8")
    llm = LLM(settings)
    assert llm.http.headers["Authorization"] == "Bearer secret"

    http = FakeHTTP(FakeResponse(200, {"data": [{"index": 0, "embedding": [0.0] * 8}]}))
    llm.http = http
    assert llm.embed_query("pytanie") == [0.0] * 8
    call = http.calls[0]
    assert call.url == "http://infer:4000/v1/embeddings", "the trailing slash must not double up"
    assert call.json == {"model": "embed-gemma:300m", "input": ["task: search result | query: pytanie"]}


def test_no_key_means_no_authorization_header(make_settings):
    llm = LLM(make_settings())
    assert "Authorization" not in llm.http.headers


def test_every_request_carries_a_user_agent(make_settings):
    """Set on the session, so embeddings and chat alike carry it without repeating it."""
    settings = make_settings(LLM_USER_AGENT="my-rag/2.0", EMBED_DIM="8")
    llm = LLM(settings)
    assert llm.http.headers["User-Agent"] == "my-rag/2.0"

    http = FakeHTTP(FakeResponse(200, {"data": [{"index": 0, "embedding": [0.0] * 8}]}))
    llm.http = http
    assert llm.embed_query("x") == [0.0] * 8
    assert "User-Agent" not in http.calls[0].headers, "the session header must not be duplicated per call"


def test_the_role_labels_which_container_called(make_settings):
    settings = make_settings(LLM_USER_AGENT="my-rag/2.0")
    assert LLM(settings).http.headers["User-Agent"] == "my-rag/2.0"
    assert LLM(settings, "ingester").http.headers["User-Agent"] == "my-rag/2.0 (ingester)"
    assert LLM(settings, "api").http.headers["User-Agent"] == "my-rag/2.0 (api)"


def test_the_default_user_agent_names_the_app_and_version(settings):
    assert settings.llm_user_agent == f"homelab-rag/{__version__}"
    assert LLM(settings).http.headers["User-Agent"] == f"homelab-rag/{__version__}"


def test_a_connection_error_is_retried_then_succeeds(make_settings, monkeypatch):
    slept = []
    monkeypatch.setattr("rag.llm.time.sleep", slept.append)
    settings = make_settings()
    http = FakeHTTP(
        requests.ConnectionError("connection refused"),
        requests.ConnectionError("connection refused"),
        FakeResponse(200, {"data": [{"index": 0, "embedding": [0.0] * 768}]}),
    )
    llm = LLM(settings)
    llm.http = http

    assert llm.embed_query("x") == [0.0] * 768
    assert len(http.calls) == 3 and slept == [2, 4]


def test_giving_up_names_the_url_and_the_last_error(make_settings, monkeypatch):
    monkeypatch.setattr("rag.llm.time.sleep", lambda _s: None)
    http = FakeHTTP(*[requests.ConnectTimeout("timed out")] * 3)
    llm = LLM(make_settings())
    llm.http = http

    with pytest.raises(LLMError, match=r"cannot reach http://dock\.lan:4000/v1/chat/completions: ConnectTimeout"):
        llm.chat({"messages": []})


def test_a_retryable_http_status_is_retried(make_settings, monkeypatch):
    monkeypatch.setattr("rag.llm.time.sleep", lambda _s: None)
    http = FakeHTTP(FakeResponse(503, text="busy"), FakeResponse(200, {"ok": True}))
    llm = LLM(make_settings())
    llm.http = http

    assert llm.chat({"messages": []}) == {"ok": True}
    assert http.calls[0].kwargs["json"]["stream"] is False, "chat() must never ask for a stream"


def test_a_permanent_http_status_raises_with_the_server_detail(make_settings, monkeypatch):
    monkeypatch.setattr("rag.llm.time.sleep", lambda _s: None)
    http = FakeHTTP(FakeResponse(401, text="invalid api key"))
    llm = LLM(make_settings())
    llm.http = http

    with pytest.raises(LLMError, match=r"returned HTTP 401: invalid api key"):
        llm.embed(["x"])
    assert http.remaining == 0, "a 4xx must not be retried"


# ---- embeddings -------------------------------------------------------------


def test_documents_are_embedded_in_batches_and_in_order(make_settings):
    settings = make_settings(EMBED_BATCH_SIZE="2", EMBED_DIM="2")
    http = FakeHTTP(
        embeddings_response([[1.0, 1.0], [2.0, 2.0]]),
        embeddings_response([[3.0, 3.0], [4.0, 4.0]]),
        embeddings_response([[5.0, 5.0]]),
    )
    llm = LLM(settings)
    llm.http = http

    assert llm.embed(["a", "b", "c", "d", "e"]) == [
        [1.0, 1.0],
        [2.0, 2.0],
        [3.0, 3.0],
        [4.0, 4.0],
        [5.0, 5.0],
    ]
    assert [call.json["input"] for call in http.calls] == [["a", "b"], ["c", "d"], ["e"]]


def test_out_of_order_results_are_put_back_in_order(make_settings):
    settings = make_settings(EMBED_DIM="1")
    http = FakeHTTP(FakeResponse(200, {"data": [{"index": 1, "embedding": [2.0]}, {"index": 0, "embedding": [1.0]}]}))
    llm = LLM(settings)
    llm.http = http

    assert llm.embed(["a", "b"]) == [[1.0], [2.0]]


def test_a_short_answer_is_an_error_not_a_silent_gap(make_settings):
    http = FakeHTTP(embeddings_response([[0.0] * 768]))
    llm = LLM(make_settings())
    llm.http = http

    with pytest.raises(LLMError, match="asked for 2 embeddings, got 1"):
        llm.embed(["a", "b"])


def test_the_dimension_message_says_what_to_do(make_settings):
    settings = make_settings(EMBED_DIM="4", EMBED_MODEL="my-model")
    http = FakeHTTP(embeddings_response([[1.0, 2.0, 3.0]]))
    llm = LLM(settings)
    llm.http = http

    with pytest.raises(LLMError, match=r"my-model returned 3 dimensions but EMBED_DIM is 4.*reset"):
        llm.embed(["a"])


def test_document_template_gets_the_title_and_chunk(make_settings):
    settings = make_settings(
        EMBED_DIM="1",
        EMBED_DOC_TEMPLATE="title: {title} | text: {text}",
    )
    http = FakeHTTP(embeddings_response([[0.0]]))
    llm = LLM(settings)
    llm.http = http

    llm.embed_documents("Faktura   2024", ["kwota 100"])
    assert http.calls[0].json["input"] == ["title: Faktura 2024 | text: kwota 100"]


def test_a_missing_title_is_still_a_valid_prefix(make_settings):
    settings = make_settings(EMBED_DIM="1")
    http = FakeHTTP(embeddings_response([[0.0]]))
    llm = LLM(settings)
    llm.http = http

    llm.embed_documents("   ", ["tresc"])
    assert http.calls[0].json["input"] == ["title: none | text: tresc"]


def test_a_long_title_is_cut(make_settings):
    settings = make_settings(EMBED_DIM="1")
    http = FakeHTTP(embeddings_response([[0.0]]))
    llm = LLM(settings)
    llm.http = http

    llm.embed_documents("x" * 500, ["tresc"])
    sent = http.calls[0].json["input"][0]
    assert "x" * 200 in sent and "x" * 201 not in sent


def test_query_template_is_applied(make_settings):
    settings = make_settings(EMBED_DIM="1", EMBED_QUERY_TEMPLATE="q: {text}")
    http = FakeHTTP(embeddings_response([[0.0]]))
    llm = LLM(settings)
    llm.http = http

    llm.embed_query("ile zapłaciłem?")
    assert http.calls[0].json["input"] == ["q: ile zapłaciłem?"]


# ---- chat -------------------------------------------------------------------


def test_chat_stream_asks_for_a_streaming_response(make_settings):
    http = FakeHTTP(FakeResponse(200, lines=[b"data: [DONE]\n\n"]))
    llm = LLM(make_settings())
    llm.http = http

    response = llm.chat_stream({"messages": []})
    assert http.calls[0].json == {"messages": [], "stream": True}
    assert http.calls[0].kwargs["stream"] is True
    assert response.status_code == 200


def test_an_unparsable_chat_reply_is_reported(make_settings):
    http = FakeHTTP(FakeResponse(200, text="<html>gateway</html>"))
    llm = LLM(make_settings())
    llm.http = http

    with pytest.raises(LLMError, match="unexpected chat response"):
        llm.chat({"messages": []})


def test_close_closes_the_session(make_settings):
    http = FakeHTTP()
    llm = LLM(make_settings())
    llm.http = http

    llm.close()
    assert http.closed
