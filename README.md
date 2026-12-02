<div align="center">
    <img src="https://upload.wikimedia.org/wikipedia/commons/6/6c/EU-LABEL_AI_GENERATED_black_transparent.svg" alt="Repo is AI Modified" width="150">
</div>

---

# Homelab RAG

Ask questions about your own documents in Open WebUI. Documents come from
Nextcloud and Paperless-ngx, are indexed in PostgreSQL with pgvector, and are
answered by the models on your local OpenAI-compatible server.

```
 Paperless-ngx :8081 ──┐  REST API (text already OCRed)
                       ├──►  ingester  ──►  pgvector  ◄──  rag-api :8765  ◄──  Open WebUI :3000
 Nextcloud :8780 ──────┘  WebDAV          (chunks +        (OpenAI-compatible,     model "homelab-rag"
                             │             vectors)         hybrid search)
                             ▼                                   │
                 embed-gemma:300m  ◄──────  inference server :4000/v1  ──────►  Qwen3.8-Flash
```

This stack adds three containers: `pgvector`, `ingester` and `rag-api`. Nextcloud,
Paperless-ngx, the inference server and Open WebUI stay as they are; the stack only
reads from the first two.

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

## Guides

| Guide | What it covers |
| --- | --- |
| [1. Implementation](docs/1-implementation.md) | Deploying the stack step by step, first sync, smoke tests |
| [2. Configuration](docs/2-configuration.md) | Every setting, Open WebUI setup, tuning, network and security |
| [3. Usage](docs/3-usage.md) | Asking questions, how sync and deduplication behave, commands, maintenance, troubleshooting |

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
rag/
  __main__.py           command line: loop, sync, serve, status, search, ask, skipped, retry-skipped, reset
  config.py             settings from environment variables
  sync.py               incremental sync and deduplication
  sources/paperless.py  Paperless-ngx REST client
  sources/nextcloud.py  Nextcloud WebDAV client
  extract.py            text from txt/md, PDF, docx, odt
  chunking.py           text normalisation and chunking
  llm.py                embeddings and chat client
  db.py                 schema and all SQL, including the hybrid search query
  retrieval.py          search, context and source list formatting
  chat.py               RAG chat flow (query rewrite, prompt, streaming)
  api.py                OpenAI-compatible HTTP API
docs/                   the three guides
```

## References

- [EmbeddingGemma model card](https://huggingface.co/google/embeddinggemma-300m): 768 dimensions, 2048-token input, query and document prompt formats
- [Paperless-ngx REST API](https://docs.paperless-ngx.com/api)
- [Open WebUI: OpenAI-compatible connections](https://docs.openwebui.com/getting-started/quick-start/connect-a-provider/starting-with-openai-compatible) and [task models](https://docs.openwebui.com/features/administration/task-models)
- [Qwen3.8-Flash-Next model card](https://huggingface.co/Qwen/Qwen3.8-Flash-Next): thinking mode switches
