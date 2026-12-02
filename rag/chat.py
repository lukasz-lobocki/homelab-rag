"""The RAG chat flow behind the OpenAI-compatible endpoint.

A request goes through: pick the question -> (follow-ups only) rewrite it into
a standalone search query -> retrieve excerpts -> put them in front of the
question -> let the chat model answer -> append the list of sources.
"""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Iterator

import requests

from .config import Settings
from .db import Database
from .llm import LLM
from .retrieval import Source, format_context, format_sources_markdown, retrieve

log = logging.getLogger("rag.chat")

_REWRITE_PROMPT = (
    "You turn the user's latest message into one standalone search query for a document "
    "search engine. Use the conversation only to resolve references such as 'it', 'that one' "
    "or 'the second'. Keep the language of the latest message, and keep names, numbers and "
    "dates. Reply with the search query only: no quotes, no explanation."
)
_SOURCES_MARKER = "\n---\n**Sources**"


@dataclass
class Prepared:
    payload: dict  # request for the chat model
    sources: list[Source] = field(default_factory=list)
    search_query: str = ""
    passthrough: bool = False


def text_of(content) -> str:
    """Plain text of a message whose content is a string or a list of parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") == "text"
        )
    return ""


def _strip_thinking(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


class RagChat:
    def __init__(self, settings: Settings):
        self.s = settings

    # ---- preparation ------------------------------------------------------

    def prepare(self, body: dict, db: Database, llm: LLM) -> Prepared:
        messages = [m for m in body.get("messages") or [] if isinstance(m, dict)]
        payload = {k: v for k, v in body.items() if k not in ("model", "messages")}
        payload.update(self.s.chat_extra_body)
        payload["model"] = self.s.chat_model

        last_user = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=None)
        question = text_of(messages[last_user].get("content")).strip() if last_user is not None else ""

        # Open WebUI's background tasks (titles, tags, follow-up suggestions) are plain
        # model calls that must not search the documents.
        prefix = self.s.passthrough_prefix
        if not question or (prefix and question.startswith(prefix)):
            payload["messages"] = messages
            return Prepared(payload=payload, passthrough=True)

        history = [m for m in messages[:last_user] if m.get("role") in ("user", "assistant")]
        search_query = question
        if self.s.query_rewrite and any(m.get("role") == "assistant" for m in history):
            search_query = self._rewrite(history, question, llm)

        sources = retrieve(self.s, db, llm, search_query)
        if sources:
            lead = (
                "Document excerpts retrieved for this question:\n\n"
                + format_context(sources)
                + "\n\n=====\n\nQuestion: "
            )
        else:
            lead = "No document excerpts were found for this question.\n\n=====\n\nQuestion: "

        system = self.s.system_prompt
        own = "\n\n".join(text_of(m.get("content")) for m in messages if m.get("role") == "system").strip()
        if own:
            system += "\n\nAdditional instructions from the user:\n" + own

        final = dict(messages[last_user])
        content = final.get("content")
        if isinstance(content, list):  # keeps images and other parts in place
            final["content"] = [{"type": "text", "text": lead}] + content
        else:
            final["content"] = lead + str(content or "")

        out = [{"role": "system", "content": system}]
        for index, message in enumerate(messages):
            if message.get("role") == "system":
                continue
            if index == last_user:
                out.append(final)
            elif message.get("role") == "assistant" and isinstance(message.get("content"), str):
                # drop the source list this service appended to earlier answers
                out.append({**message, "content": message["content"].split(_SOURCES_MARKER)[0].rstrip()})
            else:
                out.append(message)
        payload["messages"] = out
        log.info("question %r -> search %r -> %d documents", question[:80], search_query[:80], len(sources))
        return Prepared(payload=payload, sources=sources, search_query=search_query)

    def _rewrite(self, history: list[dict], question: str, llm: LLM) -> str:
        lines = []
        for message in history[-6:]:
            text = _strip_thinking(text_of(message.get("content")).split(_SOURCES_MARKER)[0])
            who = "User" if message.get("role") == "user" else "Assistant"
            lines.append(f"{who}: {text[:600]}")
        payload = {
            "model": self.s.chat_model,
            "messages": [
                {"role": "system", "content": _REWRITE_PROMPT},
                {
                    "role": "user",
                    "content": "Conversation:\n" + "\n".join(lines) + f"\n\nLatest message: {question}\n\nSearch query:",
                },
            ],
            "temperature": 0,
            **self.s.rewrite_extra_body,
        }
        try:
            reply = llm.chat(payload)
            text = _strip_thinking(reply["choices"][0]["message"].get("content") or "")
        except Exception as exc:  # the rewrite is an optimisation; never fail the question over it
            log.warning("query rewrite failed, searching with the original message: %s", exc)
            return question
        first_line = next((line.strip() for line in text.splitlines() if line.strip()), "")
        return first_line.strip("\"'` ")[:400] or question

    # ---- answering --------------------------------------------------------

    def _sources_text(self, prepared: Prepared, answer: str) -> str:
        if prepared.passthrough or not self.s.show_sources:
            return ""
        return format_sources_markdown(prepared.sources, answer)

    def complete(self, prepared: Prepared, llm: LLM) -> dict:
        reply = llm.chat(prepared.payload)
        reply["model"] = self.s.rag_model_name
        try:
            message = reply["choices"][0]["message"]
            if isinstance(message.get("content"), str):
                message["content"] += self._sources_text(prepared, message["content"])
        except (KeyError, IndexError, TypeError):
            pass
        return reply

    def open_stream(self, prepared: Prepared, llm: LLM) -> requests.Response:
        """Connect to the chat model. Errors surface here, before any byte is streamed."""
        return llm.chat_stream(prepared.payload)

    def stream(self, prepared: Prepared, upstream: requests.Response) -> Iterator[str]:
        """Relay the model's server-sent events, adding the sources before the final chunk."""
        chunk_id = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())
        answer: list[str] = []
        sources_sent = False

        def event(obj: dict) -> str:
            return "data: " + json.dumps(obj, ensure_ascii=False) + "\n\n"

        def content_chunk(text: str | None, finish: str | None = None) -> dict:
            return {
                "id": chunk_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": self.s.rag_model_name,
                "choices": [{"index": 0, "delta": {"content": text} if text else {}, "finish_reason": finish}],
            }

        try:
            for raw in upstream.iter_lines(chunk_size=256):
                if not raw.startswith(b"data:"):
                    continue  # blank separators and keep-alive comments
                data = raw[5:].strip()
                if data == b"[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except ValueError:
                    continue
                if not isinstance(obj, dict):
                    continue
                obj["model"] = self.s.rag_model_name
                chunk_id = obj.get("id") or chunk_id
                choices = obj.get("choices") or []
                if choices:
                    piece = (choices[0].get("delta") or {}).get("content")
                    if isinstance(piece, str):
                        answer.append(piece)
                    if choices[0].get("finish_reason") and not sources_sent:
                        sources_sent = True
                        text = self._sources_text(prepared, "".join(answer))
                        if text:
                            yield event(content_chunk(text))
                yield event(obj)
            if not sources_sent:  # the model's stream ended without a final chunk
                text = self._sources_text(prepared, "".join(answer))
                if text:
                    yield event(content_chunk(text))
                yield event(content_chunk(None, "stop"))
            yield "data: [DONE]\n\n"
        except requests.RequestException as exc:
            log.error("the chat model's stream broke off: %s", exc)
            yield event(content_chunk("\n\n*The answer was cut off: the connection to the chat model was lost.*"))
            yield event(content_chunk(None, "stop"))
            yield "data: [DONE]\n\n"
        finally:
            upstream.close()
