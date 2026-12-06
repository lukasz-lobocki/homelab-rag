"""Client for the OpenAI-compatible inference server (embeddings and chat)."""

from __future__ import annotations

import logging
import re
import time

import requests

from .config import Settings

log = logging.getLogger("rag.llm")

_RETRY_STATUS = {429, 500, 502, 503, 504}


class LLMError(RuntimeError):
    pass


def vector_literal(vector: list[float]) -> str:
    """pgvector's text input format."""
    return "[" + ",".join(format(float(x), ".8g") for x in vector) + "]"


class LLM:
    def __init__(self, settings: Settings, role: str = ""):
        """`role` labels the caller in the User-Agent ("ingester", "api"), so the
        inference server's logs can tell a sync's embeddings from a question."""
        self.s = settings
        self.base = settings.openai_base_url
        self.http = requests.Session()
        self.http.headers["User-Agent"] = settings.llm_user_agent + (f" ({role})" if role else "")
        if settings.openai_api_key:
            self.http.headers["Authorization"] = f"Bearer {settings.openai_api_key}"

    def close(self) -> None:
        self.http.close()

    def _post(self, path: str, payload: dict, timeout: float, stream: bool = False) -> requests.Response:
        url = self.base + path
        last_error = ""
        for attempt in range(3):
            if attempt:
                time.sleep(2 * attempt)
            try:
                response = self.http.post(url, json=payload, timeout=(10, timeout), stream=stream)
            except requests.RequestException as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                continue
            if response.status_code in _RETRY_STATUS and attempt < 2:
                last_error = f"HTTP {response.status_code}"
                response.close()
                continue
            if response.status_code >= 400:
                detail = response.text[:500]
                response.close()
                raise LLMError(f"{url} returned HTTP {response.status_code}: {detail}")
            return response
        raise LLMError(f"cannot reach {url}: {last_error}")

    # ---- embeddings -----------------------------------------------------

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        size = self.s.embed_batch_size
        for start in range(0, len(texts), size):
            batch = texts[start : start + size]
            response = self._post("/embeddings", {"model": self.s.embed_model, "input": batch}, self.s.llm_timeout)
            try:
                data = response.json()["data"]
            except (ValueError, KeyError, TypeError) as exc:
                raise LLMError(f"unexpected embeddings response: {response.text[:300]}") from exc
            if len(data) != len(batch):
                raise LLMError(f"asked for {len(batch)} embeddings, got {len(data)}")
            for item in sorted(data, key=lambda d: d.get("index", 0)):
                vector = item["embedding"]
                if len(vector) != self.s.embed_dim:
                    raise LLMError(
                        f"model {self.s.embed_model} returned {len(vector)} dimensions but EMBED_DIM is "
                        f"{self.s.embed_dim}; set EMBED_DIM={len(vector)} and run `reset`"
                    )
                vectors.append(vector)
        return vectors

    def embed_documents(self, title: str, chunks: list[str]) -> list[list[float]]:
        title = re.sub(r"\s+", " ", title or "").strip()[:200] or "none"
        template = self.s.embed_doc_template.replace("{title}", title)
        return self.embed([template.replace("{text}", chunk) for chunk in chunks])

    def embed_query(self, query: str) -> list[float]:
        return self.embed([self.s.embed_query_template.replace("{text}", query)])[0]

    # ---- chat -------------------------------------------------------------

    def chat(self, payload: dict) -> dict:
        response = self._post("/chat/completions", {**payload, "stream": False}, self.s.llm_timeout)
        try:
            return response.json()
        except ValueError as exc:
            raise LLMError(f"unexpected chat response: {response.text[:300]}") from exc

    def chat_stream(self, payload: dict) -> requests.Response:
        """Returns the open streaming response; the caller iterates and closes it."""
        return self._post("/chat/completions", {**payload, "stream": True}, self.s.llm_timeout, stream=True)
