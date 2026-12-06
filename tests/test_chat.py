"""The RAG chat flow: what is sent to the model and what comes back."""

from __future__ import annotations

import json

import pytest
import requests

from rag.chat import RagChat, text_of
from rag.db import Hit
from tests.doubles import FakeDatabase, FakeResponse


class FakeLLM:
    """Answers both halves of the round trip without an inference server."""

    def __init__(self, answer: str = "Kwota wynosi 100 zł.", reply_error: Exception | None = None):
        self.embedded: list[str] = []
        self.chats: list[dict] = []
        self.answer = answer
        self.reply_error = reply_error

    def embed_query(self, text: str) -> list[float]:
        self.embedded.append(text)
        return [0.0, 0.0]

    def chat(self, payload: dict) -> dict:
        self.chats.append(payload)
        if self.reply_error is not None:
            raise self.reply_error
        return {"choices": [{"message": {"role": "assistant", "content": self.answer}, "finish_reason": "stop"}]}

    def chat_stream(self, payload: dict):
        self.chats.append(payload)
        return FakeResponse(200, lines=sse_chunks(self.answer))

    def close(self) -> None:
        pass


def sse_chunks(text: str, finish: bool = True) -> list[bytes]:
    lines = [b"data: " + json.dumps({"id": "c1", "choices": [{"index": 0, "delta": {"content": text}}]}).encode()]
    if finish:
        lines.append(b"data: " + json.dumps({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}).encode())
    lines.append(b"data: [DONE]\n\n")
    return lines


def one_hit_db(settings, text: str = "Kwota faktury to 100 zł.") -> FakeDatabase:
    return FakeDatabase(
        settings,
        search_hits=[Hit(1, 7, 0, text, 0.033, 0.82)],
        doc_info={
            7: {
                "title": "Faktura",
                "locations": [
                    {
                        "source": "paperless",
                        "source_id": "12",
                        "title": "Faktura 2/2024",
                        "path": None,
                        "metadata": {"date": "2024-03-02"},
                        "source_modified": None,
                    }
                ],
            }
        },
    )


def messages(*pairs: tuple[str, str]) -> list[dict]:
    return [{"role": role, "content": content} for role, content in pairs]


# ---- message content --------------------------------------------------------


def test_text_of_reads_a_string():
    assert text_of("hello") == "hello"


def test_text_of_joins_the_text_parts_of_a_list():
    content = [
        {"type": "text", "text": "pierwszy"},
        {"type": "image_url", "image_url": {"url": "http://x/y.png"}},
        {"type": "text", "text": "drugi"},
    ]
    assert text_of(content) == "pierwszy\ndrugi"


def test_text_of_survives_what_it_cannot_read():
    assert text_of(None) == ""
    assert text_of(42) == ""
    assert text_of([{"no_type": 1}, "plain string part"]) == ""


# ---- passthrough ------------------------------------------------------------


def test_open_webui_task_messages_never_search(settings):
    chat = RagChat(settings)
    body = {"messages": messages(("user", "### Task: generate a short title"))}
    prepared = chat.prepare(body, FakeDatabase(settings), FakeLLM())
    assert prepared.passthrough is True
    assert prepared.sources == []
    assert prepared.payload["messages"] == body["messages"]


def test_an_empty_question_is_passed_through(settings):
    chat = RagChat(settings)
    prepared = chat.prepare({"messages": messages(("user", "   "))}, FakeDatabase(settings), FakeLLM())
    assert prepared.passthrough is True


def test_a_custom_prefix_replaces_the_default(make_settings):
    settings = make_settings(PASSTHROUGH_PREFIX="TASK:")
    prepared = RagChat(settings).prepare({"messages": messages(("user", "TASK: tags"))}, FakeDatabase(settings), FakeLLM())
    assert prepared.passthrough is True


def test_only_a_question_starting_with_the_prefix_skips_retrieval(settings):
    db = one_hit_db(settings)
    prepared = RagChat(settings).prepare({"messages": messages(("user", "what does ### Task: mean?"))}, db, FakeLLM())
    assert prepared.passthrough is False
    assert db.calls[0][0] == "search", "the prefix only counts at the very start of the question"


# ---- preparation ------------------------------------------------------------


def test_the_model_name_and_extra_body_are_replaced(settings, make_settings):
    tuned = make_settings(CHAT_MODEL="qwen", CHAT_EXTRA_BODY='{"enable_thinking": false}')
    prepared = RagChat(tuned).prepare(
        {"model": "homelab-rag", "temperature": 0.7, "user": "ada", "messages": messages(("user", "### Task: t"))},
        FakeDatabase(tuned),
        FakeLLM(),
    )
    assert prepared.payload["model"] == "qwen"
    assert prepared.payload["temperature"] == 0.7, "generation parameters are passed through"
    assert prepared.payload["enable_thinking"] is False, "CHAT_EXTRA_BODY is merged in"


def test_excerpts_go_in_front_of_the_question(settings):
    llm = FakeLLM()
    prepared = RagChat(settings).prepare({"messages": messages(("user", "Ile zapłaciłem?"))}, one_hit_db(settings), llm)

    assert llm.embedded == ["Ile zapłaciłem?"]
    assert prepared.search_query == "Ile zapłaciłem?"
    out = prepared.payload["messages"]
    assert out[0]["role"] == "system"
    assert out[-1]["role"] == "user"
    assert out[-1]["content"].startswith("Document excerpts retrieved for this question:")
    assert "[1] Faktura 2/2024" in out[-1]["content"]
    assert out[-1]["content"].endswith("=====\n\nQuestion: Ile zapłaciłem?")


def test_a_question_without_results_says_so(settings):
    db = FakeDatabase(settings, search_hits=[])
    prepared = RagChat(settings).prepare({"messages": messages(("user", "pogoda?"))}, db, FakeLLM())
    assert prepared.payload["messages"][-1]["content"].startswith("No document excerpts were found")
    assert prepared.sources == []


def test_the_last_user_message_is_the_question(settings):
    body = {"messages": messages(("user", "pierwsze"), ("assistant", "odpowiedz"), ("user", "drugie"))}
    prepared = RagChat(settings).prepare(body, one_hit_db(settings), FakeLLM())
    assert prepared.payload["messages"][-1]["content"].endswith("Question: drugie")


def test_the_callers_own_system_prompt_becomes_additional_instructions(settings):
    body = {"messages": messages(("system", "Odpowiadaj tabelą."), ("user", "Ile zapłaciłem?"))}
    prepared = RagChat(settings).prepare(body, one_hit_db(settings), FakeLLM())

    system = prepared.payload["messages"][0]["content"]
    assert system.startswith(settings.system_prompt)
    assert system.endswith("Additional instructions from the user:\nOdpowiadaj tabelą.")
    assert [m["role"] for m in prepared.payload["messages"]] == ["system", "user"], "the caller's system row is folded in"


def test_the_caller_system_prompt_is_folded_in_not_repeated(settings):
    body = {
        "messages": messages(
            ("user", "pytanie"),
            ("system", "Odpowiadaj po polsku."),
            ("tool", "wynik narzędzia"),
            ("assistant", "odpowiedź"),
            ("user", "a ile w zeszłym roku?"),
        )
    }
    prepared = RagChat(settings).prepare(body, one_hit_db(settings), FakeLLM())
    roles = [m["role"] for m in prepared.payload["messages"]]
    assert roles.count("system") == 1, "the caller's system message becomes part of the RAG prompt"
    assert roles == ["system", "user", "tool", "assistant", "user"], "other roles are forwarded untouched"
    system = prepared.payload["messages"][0]["content"]
    assert "Additional instructions from the user:\nOdpowiadaj po polsku." in system


def test_source_lists_appended_to_earlier_answers_are_removed(settings):
    earlier = "Kwota to 100 zł.\n\n---\n**Sources**\n\n- **[1]** [Faktura](http://p/12)\n"
    body = {"messages": messages(("user", "ile?"), ("assistant", earlier), ("user", "a netto?"))}
    prepared = RagChat(settings).prepare(body, one_hit_db(settings), FakeLLM())
    history = [m for m in prepared.payload["messages"] if m["role"] == "assistant"]
    assert history[0]["content"] == "Kwota to 100 zł."


def test_images_stay_attached_to_the_question(settings):
    image = {"type": "image_url", "image_url": {"url": "http://x/y.png"}}
    body = {"messages": [{"role": "user", "content": [{"type": "text", "text": "co to jest?"}, image]}]}
    prepared = RagChat(settings).prepare(body, one_hit_db(settings), FakeLLM())
    content = prepared.payload["messages"][-1]["content"]
    assert isinstance(content, list), "a multimodal question stays a list of parts"
    assert content[0] == {"type": "text", "text": content[0]["text"]}
    assert content[0]["text"].startswith("Document excerpts retrieved")
    assert content[-1] == image, "the image survives next to the excerpts"


# ---- query rewrite ----------------------------------------------------------


def test_a_follow_up_is_rewritten_into_a_standalone_query(settings):
    llm = FakeLLM(answer='"A ile kosztował serwis w 2024?"\ndalsze zdanie')
    body = {"messages": messages(("user", "ile kosztowała drukarka?"), ("assistant", "1200 zł."), ("user", "a serwis?"))}
    prepared = RagChat(settings).prepare(body, one_hit_db(settings), llm)

    assert prepared.search_query == "A ile kosztował serwis w 2024?", "quotes are stripped, first line only"
    assert llm.embedded == ["A ile kosztował serwis w 2024?"]
    assert llm.chats[0]["temperature"] == 0
    assert "Latest message: a serwis?" in llm.chats[0]["messages"][-1]["content"]
    assert prepared.payload["messages"][-1]["content"].endswith("Question: a serwis?"), "the model still sees the original"


def test_the_first_question_of_a_conversation_is_not_rewritten(settings):
    llm = FakeLLM()
    RagChat(settings).prepare({"messages": messages(("user", "pierwsze pytanie"))}, one_hit_db(settings), llm)
    assert llm.chats == []


def test_rewrite_can_be_switched_off(make_settings):
    settings = make_settings(QUERY_REWRITE="false")
    llm = FakeLLM()
    body = {"messages": messages(("user", "a"), ("assistant", "b"), ("user", "c"))}
    prepared = RagChat(settings).prepare(body, one_hit_db(settings), llm)
    assert prepared.search_query == "c"
    assert llm.chats == []


def test_a_failing_rewrite_does_not_lose_the_question(settings):
    llm = FakeLLM(reply_error=requests.ConnectionError("inference server down"))
    body = {"messages": messages(("user", "a"), ("assistant", "b"), ("user", "ile faktur?"))}
    prepared = RagChat(settings).prepare(body, one_hit_db(settings), llm)
    assert prepared.search_query == "ile faktur?"


def test_an_empty_rewrite_falls_back_to_the_original(settings):
    llm = FakeLLM(answer="\n\n   ")
    body = {"messages": messages(("user", "a"), ("assistant", "b"), ("user", "ile faktur?"))}
    assert RagChat(settings).prepare(body, one_hit_db(settings), llm).search_query == "ile faktur?"


def test_a_long_rewrite_is_cut(settings):
    llm = FakeLLM(answer="x" * 900)
    body = {"messages": messages(("user", "a"), ("assistant", "b"), ("user", "c"))}
    assert len(RagChat(settings).prepare(body, one_hit_db(settings), llm).search_query) == 400


# ---- answering --------------------------------------------------------------


def test_a_plain_answer_gets_the_source_list_and_our_model_name(settings):
    llm = FakeLLM(answer="Kwota to 100 zł. [1]")
    prepared = RagChat(settings).prepare({"messages": messages(("user", "ile?"))}, one_hit_db(settings), llm)
    reply = RagChat(settings).complete(prepared, llm)

    assert reply["model"] == "homelab-rag"
    content = reply["choices"][0]["message"]["content"]
    assert content.startswith("Kwota to 100 zł. [1]")
    assert "**Sources**" in content
    assert "http://dock.lan:8081/documents/12/details" in content


def test_sources_can_be_switched_off(make_settings):
    settings = make_settings(SHOW_SOURCES="false")
    llm = FakeLLM(answer="Kwota to 100 zł.")
    prepared = RagChat(settings).prepare({"messages": messages(("user", "ile?"))}, one_hit_db(settings), llm)
    reply = RagChat(settings).complete(prepared, llm)
    assert reply["choices"][0]["message"]["content"] == "Kwota to 100 zł."


def test_a_passthrough_reply_is_returned_as_is(settings):
    llm = FakeLLM(answer="Tytuł rozmowy")
    prepared = RagChat(settings).prepare({"messages": messages(("user", "### Task: title"))}, FakeDatabase(settings), llm)
    reply = RagChat(settings).complete(prepared, llm)
    assert reply["choices"][0]["message"]["content"] == "Tytuł rozmowy"
    assert reply["model"] == "homelab-rag"


def test_an_unexpected_reply_shape_does_not_raise(settings):
    class Broken(FakeLLM):
        def chat(self, payload):
            return {"unexpected": True}

    prepared = RagChat(settings).prepare({"messages": messages(("user", "### Task: t"))}, FakeDatabase(settings), FakeLLM())
    assert RagChat(settings).complete(prepared, Broken()) == {"unexpected": True, "model": "homelab-rag"}


# ---- streaming --------------------------------------------------------------


def collect(stream) -> tuple[list[dict], str]:
    """Splits a server-sent event stream into JSON payloads and all streamed text."""
    payloads, text = [], ""
    for event in stream:
        data = event.removeprefix("data: ").strip()
        if data == "[DONE]":
            continue
        payload = json.loads(data)
        payloads.append(payload)
        text += payload["choices"][0]["delta"].get("content", "")
    return payloads, text


def test_stream_relays_the_answer_then_appends_the_sources(settings):
    llm = FakeLLM(answer="Kwota to 100 zł.")
    prepared = RagChat(settings).prepare({"messages": messages(("user", "ile?"))}, one_hit_db(settings), llm)
    upstream = llm.chat_stream(prepared.payload)

    payloads, text = collect(RagChat(settings).stream(prepared, upstream))

    assert "Kwota to 100 zł." in text
    assert "**Sources**" in text, "the source list arrives inside the stream"
    assert text.index("**Sources**") > text.index("Kwota")
    assert payloads[-1]["choices"][0]["finish_reason"] == "stop", "the last chunk still ends the answer"
    assert all(p["model"] == "homelab-rag" for p in payloads)
    assert payloads[-1]["model"] == "homelab-rag"
    assert upstream.closed


def test_stream_ends_with_done_exactly_once(settings):
    llm = FakeLLM(answer="tak")
    prepared = RagChat(settings).prepare({"messages": messages(("user", "### Task: t"))}, FakeDatabase(settings), llm)
    raw = "".join(RagChat(settings).stream(prepared, llm.chat_stream(prepared.payload)))
    assert raw.count("data: [DONE]\n\n") == 1
    assert raw.endswith("data: [DONE]\n\n")


def test_a_stream_that_forgets_to_finish_still_gets_sources_and_a_stop_chunk(settings):
    llm = FakeLLM(answer="tylko treść")
    prepared = RagChat(settings).prepare({"messages": messages(("user", "ile?"))}, one_hit_db(settings), llm)
    upstream = FakeResponse(200, lines=sse_chunks("tylko treść", finish=False))

    payloads, text = collect(RagChat(settings).stream(prepared, upstream))
    assert "**Sources**" in text
    assert payloads[-1]["choices"][0]["finish_reason"] == "stop"


def test_comments_and_blank_separators_are_not_forwarded(settings):
    llm = FakeLLM(answer="a")
    prepared = RagChat(settings).prepare({"messages": messages(("user", "### Task: t"))}, FakeDatabase(settings), llm)
    upstream = FakeResponse(200, lines=[b": keep-alive", b"", b"data: [DONE]\n\n"])
    events = list(RagChat(settings).stream(prepared, upstream))
    assert len(events) == 2, "one synthesised closing chunk and [DONE]"
    assert events[-1] == "data: [DONE]\n\n"
    assert json.loads(events[0][6:])["choices"][0]["finish_reason"] == "stop"


def test_a_broken_upstream_connection_says_so(settings):
    llm = FakeLLM(answer="a")
    prepared = RagChat(settings).prepare({"messages": messages(("user", "ile?"))}, one_hit_db(settings), llm)

    class Cutting(FakeResponse):
        def iter_lines(self, chunk_size: int = 0):
            yield b'data: {"choices": [{"index": 0, "delta": {"content": "Kwota"}}]}'
            raise requests.ConnectionError("connection reset")

    upstream = Cutting(200)
    payloads, text = collect(RagChat(settings).stream(prepared, upstream))
    assert "Kwota" in text
    assert "cut off" in text
    assert payloads[-1]["choices"][0]["finish_reason"] == "stop"
    assert upstream.closed, "the connection is closed even when the stream breaks"


def test_a_broken_stream_apologises_even_in_passthrough_mode(settings):
    prepared = RagChat(settings).prepare({"messages": messages(("user", "### Task: t"))}, FakeDatabase(settings), FakeLLM())

    class Cutting(FakeResponse):
        def iter_lines(self, chunk_size: int = 0):
            raise requests.ConnectionError("connection reset")

    _payloads, text = collect(RagChat(settings).stream(prepared, Cutting(200)))
    assert "The answer was cut off" in text
    assert "connection reset" not in text, "the requests detail stays out of the user's answer"


def test_malformed_upstream_chunks_are_skipped(settings):
    prepared = RagChat(settings).prepare({"messages": messages(("user", "### Task: t"))}, FakeDatabase(settings), FakeLLM())
    upstream = FakeResponse(
        200,
        lines=[b"data: {not json", b"data: [1, 2]", b'data: {"choices": [{"index": 0, "delta": {"content": "ok"}}]}', b"data: [DONE]\n\n"],
    )
    payloads, text = collect(RagChat(settings).stream(prepared, upstream))
    assert text == "ok"
    assert all(isinstance(p, dict) for p in payloads)


def test_open_stream_opens_the_upstream_before_anything_is_sent(settings):
    prepared = RagChat(settings).prepare({"messages": messages(("user", "ile?"))}, one_hit_db(settings), FakeLLM())
    response = RagChat(settings).open_stream(prepared, FakeLLM())
    assert response.status_code == 200