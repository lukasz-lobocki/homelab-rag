<div align="center">
    <img src="https://img.shields.io/badge/AI--coded-Human--reviewed-blue?style=for-the-badge" alt="This repo used AI">
</div>

# Homelab RAG

Ask questions about your own documents in Open WebUI without duplicating your source files. Documents served by Nextcloud and Paperless-ngx are indexed in PostgreSQL with pgvector, and are answered by the models on your local OpenAI-compatible server.

## IKEA approach

This is more of a step-by-step assemby instruction than opaque black box. All required parts and tools included.

| Guide | What it covers |
| --- | --- |
| [Implementation](docs/1-implementation.md) | Deploying the stack step by step, first sync, smoke tests |
| [Configuration](docs/2-configuration.md) | Every setting, Open WebUI setup, tuning, network and security |
| [Usage](docs/3-usage.md) | Asking questions, how sync and deduplication behave, commands, maintenance, troubleshooting |

## Quick start

```bash
cp .env.example .env
nano .env                                  # fill in the four values marked REQUIRED
docker compose up -d --build
docker compose logs -f ingester            # wait for the first sync summary, then Ctrl+C
docker compose exec ingester python -m rag status
docker compose exec ingester python -m rag ask "What is in my documents about ...?"
```

Then, in Open WebUI: **Admin Panel > Settings > Connections > Manage OpenAI API
Connections > Add Connection**, URL `http://dock.lan:8765/v1`, and pick the model
`homelab-rag` in a new chat.

![image](docs/flow_image.svg)

This stack adds three containers: `pgvector`, `ingester` and `rag-api`. Nextcloud,
Paperless-ngx, the inference server and Open WebUI stay as they are; the stack only
reads from the first two.

## No duplicates

Each file or document passes these checks, and stops at the first that matches:

| Check | Result |
| --- | --- |
| Same version as at the last sync (Paperless `modified`, Nextcloud etag) | Not downloaded, nothing done |
| Same file bytes as something already indexed, including a Nextcloud file that also lives in Paperless-ngx | Linked to the existing entry, nothing embedded |
| Same text as an existing entry | Linked to the existing entry, nothing embedded |
| None of the above | Chunked, embedded and stored once |

The database holds text chunks and vectors only; the files themselves stay in
Nextcloud and Paperless-ngx. Details are in the [usage guide](docs/3-usage.md#how-duplicates-are-avoided).

## Layout

```
docker-compose.yml      the three services
.env.example            settings template (copy to .env)
Dockerfile              one image for ingester and rag-api
requirements.txt
requirements-dev.txt    pytest + httpx, for the unit tests only (not in the image)
rag/
  __main__.py           command line: loop, sync, serve, status, search, ask, skipped, retry-skipped, reset
  config.py             settings from environment variables
  sync.py               incremental sync and deduplication
  sources/paperless.py  Paperless-ngx REST client
  sources/nextcloud.py  Nextcloud WebDAV client
  extract.py            every input through docling: PDF, Word, OpenDocument, Excel, PowerPoint, HTML, CSV, LaTeX, mail (.eml/.msg), plain text and Paperless-ngx OCR text
  chunking.py           text normalisation, hashing and docling's structure-aware chunker
  llm.py                embeddings and chat client
  db.py                 schema and all SQL, including the hybrid search query
  retrieval.py          search, context and source list formatting
  chat.py               RAG chat flow (query rewrite, prompt, streaming)
  api.py                OpenAI-compatible HTTP API
docs/                   the three guides
tests/                  unit tests (see requirements-dev.txt); no database or server needed
.github/workflows/      publish-ghcr.yml pushes the image to ghcr.io on request
```

## References

- [EmbeddingGemma model card](https://huggingface.co/google/embeddinggemma-300m): 768 dimensions, 2048-token input, query and document prompt formats
- [Paperless-ngx REST API](https://docs.paperless-ngx.com/api)
- [Nextcloud WebDAV](https://docs.nextcloud.com/server/stable/developer_manual/client_apis/WebDAV/basic.html)
- [Open WebUI: OpenAI-compatible connections](https://docs.openwebui.com/getting-started/quick-start/connect-a-provider/starting-with-openai-compatible) and [task models](https://docs.openwebui.com/features/administration/task-models)
- [Qwen3.8-Flash-Next model card](https://huggingface.co/Qwen/Qwen3.8-Flash-Next): thinking mode switches
