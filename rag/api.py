"""OpenAI-compatible HTTP API that Open WebUI talks to.

Endpoints
  GET  /health                 liveness probe (no auth)
  GET  /v1/models              lists the single RAG model
  POST /v1/chat/completions    answers with retrieved context (streaming or not)
  GET  /v1/search?q=...&k=5    retrieval only, for debugging
  GET  /v1/status              index statistics
"""

from __future__ import annotations

import contextlib
import hmac
import logging

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

from .chat import RagChat
from .config import Settings
from .db import Database
from .llm import LLM, LLMError
from .retrieval import retrieve

log = logging.getLogger("rag.api")


def _error(status: int, message: str, kind: str = "invalid_request_error") -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": kind, "code": status}}, status_code=status)


def create_app(settings: Settings | None = None) -> Starlette:
    settings = settings or Settings.from_env()
    chat = RagChat(settings)

    @contextlib.asynccontextmanager
    async def lifespan(_app):
        def startup() -> None:
            with Database(settings).connect(wait_seconds=60) as db:
                db.init_schema()

        await run_in_threadpool(startup)
        log.info("RAG API ready: model %r answers with %r", settings.rag_model_name, settings.chat_model)
        yield

    def authorized(request: Request) -> bool:
        if not settings.rag_api_key:
            return True
        header = request.headers.get("authorization", "")
        token = header[7:].strip() if header.lower().startswith("bearer ") else ""
        return hmac.compare_digest(token.encode(), settings.rag_api_key.encode())

    async def health(_request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok"})

    async def models(request: Request) -> JSONResponse:
        if not authorized(request):
            return _error(401, "invalid API key", "authentication_error")
        model = {"id": settings.rag_model_name, "object": "model", "created": 0, "owned_by": "homelab-rag"}
        return JSONResponse({"object": "list", "data": [model]})

    async def chat_completions(request: Request):
        if not authorized(request):
            return _error(401, "invalid API key", "authentication_error")
        try:
            body = await request.json()
        except ValueError:
            return _error(400, "request body must be JSON")
        if not isinstance(body, dict) or not isinstance(body.get("messages"), list):
            return _error(400, "'messages' must be a list")
        wants_stream = bool(body.get("stream"))

        def work():
            llm = LLM(settings, "api")
            try:
                with Database(settings) as db:
                    prepared = chat.prepare(body, db, llm)
                if wants_stream:
                    return prepared, chat.open_stream(prepared, llm)
                return prepared, chat.complete(prepared, llm)
            finally:
                if not wants_stream:
                    llm.close()

        try:
            prepared, result = await run_in_threadpool(work)
        except LLMError as exc:
            log.error("inference server error: %s", exc)
            return _error(502, f"inference server error: {exc}", "upstream_error")
        except Exception as exc:
            log.exception("chat request failed")
            return _error(500, f"{type(exc).__name__}: {exc}", "server_error")

        if wants_stream:
            return StreamingResponse(
                chat.stream(prepared, result),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        return JSONResponse(result)

    async def search(request: Request) -> JSONResponse:
        if not authorized(request):
            return _error(401, "invalid API key", "authentication_error")
        query = request.query_params.get("q", "").strip()
        if not query:
            return _error(400, "pass the query as ?q=...")
        try:
            top_k = int(request.query_params.get("k", settings.top_k))
        except ValueError:
            return _error(400, "k must be a number")

        def work():
            llm = LLM(settings, "api")
            try:
                with Database(settings) as db:
                    return retrieve(settings, db, llm, query, max(1, min(top_k, 50)))
            finally:
                llm.close()

        try:
            sources = await run_in_threadpool(work)
        except LLMError as exc:
            return _error(502, f"inference server error: {exc}", "upstream_error")
        return JSONResponse(
            {
                "query": query,
                "results": [
                    {
                        "number": s.number,
                        "title": s.title,
                        "score": round(s.score, 5),
                        "similarity": round(s.similarity, 4),
                        "places": [{"source": p.source, "url": p.url, "path": p.path} for p in s.places],
                        "excerpts": [text for _i, text in s.excerpts],
                    }
                    for s in sources
                ],
            }
        )

    async def status(request: Request) -> JSONResponse:
        if not authorized(request):
            return _error(401, "invalid API key", "authentication_error")

        def work():
            with Database(settings) as db:
                return db.stats()

        return JSONResponse(await run_in_threadpool(work))

    return Starlette(
        routes=[
            Route("/health", health),
            Route("/v1/models", models),
            Route("/v1/chat/completions", chat_completions, methods=["POST"]),
            Route("/v1/search", search),
            Route("/v1/status", status),
        ],
        lifespan=lifespan,
    )
