# Homelab RAG

Self-hosted RAG stack: reads documents from **Nextcloud** (WebDAV) and **Paperless-ngx**
(REST), embeds them into **PostgreSQL + pgvector**, and answers questions through an
**OpenAI-compatible HTTP API** that Open WebUI connects to. Read-only towards both
source systems; nothing is ever written back to them.

The three user guides in [`docs/`](../docs) are the product documentation, not internal
notes. They are written for a non-developer homelab owner and are the source of truth
for behaviour, every setting, and the troubleshooting table.

## Commands

There is a unit test suite but no linter or formatter, and no pipeline that runs on push
or pull request. Do not add a linter or CI unless asked. The one workflow,
[.github/workflows/publish-ghcr.yml](../.github/workflows/publish-ghcr.yml), is manual
(`workflow_dispatch`) and only publishes the image; see [Releasing](#releasing).

Run the tests with:

```bash
.venv/bin/pip install -r requirements-dev.txt   # once; pytest + httpx, not in the image
.venv/bin/python -m pytest                      # whole suite, under a second
.venv/bin/python -m pytest tests/test_sync.py -q -k delete_guard
```

[tests/](../tests) covers everything that does not need PostgreSQL, Nextcloud,
Paperless-ngx or the inference server: settings parsing, chunking, extraction, the two
source clients, the sync decisions, retrieval formatting, the chat flow, the HTTP API and
the CLI's exit codes. `tests/doubles.py` holds the stand-ins — a recording
`requests.Session` (`FakeHTTP`) and an in-memory `Database` (`FakeDatabase`) — and
`tests/conftest.py` gives every test an empty environment via the `clean_env`, `settings`
and `make_settings` fixtures. Never make a test reach the network or a database; extend a
double instead. Tests assert on behaviour the guides document (error wording, exit codes,
status payloads), so when such text is deliberately changed, update the matching assertion
rather than weakening it.

Also run the workflow's smoke test after any change; it works on the host too:

```bash
.venv/bin/python -m rag --help
.venv/bin/python -c "import rag.api, rag.chat, rag.db, rag.extract, rag.llm, rag.retrieval, rag.sync"
```

Neither needs the database. They prove the CLI parses and every module imports — nothing
more, which is why the suite above exists.

```bash
docker compose up -d --build     # build + deploy; the only real build step
docker compose up -d             # re-create containers after a changed .env
docker compose logs -f ingester  # sync activity
docker compose logs -f rag-api   # one line per question
docker compose down -v           # remove everything including the index
```

Everything runtime-facing goes through one CLI, `python -m rag <command>`
([rag/__main__.py](../rag/__main__.py)). The image's `ENTRYPOINT` is `python -m rag`, but
only `docker compose run` applies it — `exec` runs its arguments directly, so after `exec`
the command has to be spelled out (as all three guides do):

```bash
docker compose exec ingester python -m rag status
docker compose exec ingester python -m rag sync --source nextcloud --force --allow-mass-delete
docker compose exec ingester python -m rag search "query" -k 10   # retrieval only, no chat model
docker compose exec ingester python -m rag ask "question"         # full round trip
docker compose exec ingester python -m rag skipped | retry-skipped
docker compose run --rm ingester reset --yes                      # delete the index
```

`search` and `status` are the closest thing to a smoke test: `search` exercises embedding,
the hybrid query and the location joins without spending a chat completion.

The local [`.venv/`](../.venv) has all dependencies installed and lets pure-Python logic
run on the host, but `pgvector`, `dock.lan` and the inference server are only resolvable
inside the Docker network — `status`, `sync`, `ask` and `serve` will block waiting for the
database when run from the host. Use the venv for quick checks of dependency-free code:

```bash
.venv/bin/python -c "from rag.extract import extract_text; from rag.chunking import chunk_document; e = extract_text('f.md', open('f.md','rb').read()); print(chunk_document(e.document, 500))"
.venv/bin/python -m rag --help
```

Host Python is 3.14, the image is `python:3.13-slim`; keep syntax within 3.13.

## Architecture

One image serves both application containers ([Dockerfile](../Dockerfile),
[docker-compose.yml](../docker-compose.yml)); they differ only by command:
`ingester` runs `loop`, `rag-api` runs `serve`. Both talk to the same `pgvector` service
and share all settings through the environment.

Data flow: `sources/{paperless,nextcloud}.py` → `extract.py` (files via `extract_text()`,
Paperless OCR text via `parse_text()`) → `chunking.py` → `llm.py` (embeddings) → `db.py`
← `retrieval.py` → `chat.py` → `api.py`.

### The three-table model is the whole design

[rag/db.py](../rag/db.py) stores `documents` (one row per unique *text*, keyed by unique
`text_hash`), `chunks` (text + `vector` + generated `tsvector`) and `locations` (one row
per Nextcloud file / Paperless-ngx document, pointing at a `document_id`). Many locations
may point at one document — that indirection is how the same file kept in both systems is
embedded once and searched once, and how deleting one copy keeps the entry alive. A
location with `document_id IS NULL` is a "skipped" item, with the reason in `detail`.
Never collapse these tables or store files in the database.

### Dedup cascade

`Syncer` ([rag/sync.py](../rag/sync.py)) evaluates each item and stops at the first match:
unchanged version (Paperless `modified` / Nextcloud etag) → identical file bytes (MD5 +
SHA-256 in `locations.checksums`) → identical normalised text (`text_hash`) → chunk,
embed, store. Consequences to preserve:

- **Paperless-ngx is synced first** so Nextcloud copies find it; `adopt_by_checksums`
  re-points earlier Nextcloud entries at the Paperless document (its text went through OCR).
- Whole Nextcloud folders are skipped via stored folder etags, saved only after a clean
  run so a failed file is retried. `NEXTCLOUD_FULL_SCAN` / `sync --force` bypass this.
- `_remove_missing` refuses to unlink more than `MAX_DELETE_RATIO` of a source (and more
  than 20 items) unless `--allow-mass-delete`. Keep this guard.
- Text must pass through `normalize_text()` before hashing, otherwise two extractions of
  one document hash differently. `extract.py` does it once, in `_finish()`, so
  `Extracted.text` is already normalised — don't normalise again in `sync.py`. Chunks are
  normalised separately inside `chunk_document()`.
- Every input becomes a `DoclingDocument`: files via `extract_text()`, Paperless-ngx OCR
  text via `parse_text()`, plain-text files by decoding locally (`_plain()`, for the
  encoding control) and handing the string to docling's Markdown backend. Keep both
  sources on that one path so one chunker serves all of them.

### Index identity

`Settings.index_identity()` (`EMBED_MODEL`, `EMBED_DIM`, `EMBED_DOC_TEMPLATE`,
`FTS_CONFIG`) is recorded in `rag_meta` and verified by `init_schema()`. These values are
baked into the vector column dimension and the generated `tsvector`, so a change makes
both containers raise `IndexMismatch` and exit rather than silently mixing vectors. Any
change to those four settings therefore needs `reset --yes` and must be documented.

### Retrieval and chat

Search is hybrid: one SQL statement in `Database.search()` ranks by vector distance and by
`ts_rank_cd`, merges the two rankings with reciprocal rank fusion, and sets
`hnsw.ef_search` to `candidates` first (an HNSW scan returns at most that many rows).
`retrieval.py` groups hits into `Source` objects with their `Place`s and formats the
context block and the trailing **Sources** list.

`RagChat.prepare()` ([rag/chat.py](../rag/chat.py)) picks the last user message, optionally
rewrites follow-ups into a standalone query, prepends excerpts, appends the caller's own
system prompt as "Additional instructions from the user", and strips previously appended
source lists out of history. Messages starting with `PASSTHROUGH_PREFIX` (`### Task:`)
skip retrieval entirely — that is Open WebUI's background task traffic (titles, tags).
Streaming relays upstream SSE chunks and injects the source list before the final chunk.

## Conventions

- **Adding a setting touches three places**: `Settings` field + parsing in `from_env()`
  (+ `validate()` if it needs bounds), a commented entry in [.env.example](../.env.example),
  and a row in the settings reference in [docs/2-configuration.md](../docs/2-configuration.md).
  All settings come from the environment through the private helpers (`_get`, `_bool`,
  `_int`, `_float`, `_csv`, `_json`) — never read `os.environ` elsewhere. `Settings` is
  frozen and built once at startup.
- **All SQL lives in `db.py`**; other modules call its methods. Uses psycopg 3 with
  `autocommit=True` and `row_factory=dict_row`, `%s` placeholders with named params in
  the search query, and `::vector` / `::text[]` / `::jsonb` casts. Identifiers that cannot
  be parameterised (`dim`, `fts`) are interpolated only after validation, and `fts_config`
  is regex-checked in `validate()` because it is interpolated into the schema.
- **Concurrency is advisory locks**: `_LOCK_SCHEMA` for schema changes, `_LOCK_SYNC` as a
  session lock so two syncs never overlap (`sync` exits 1 if the lock is held).
- **Errors are one actionable line, not a traceback.** `main()` catches everything and
  prints `Error: Type: message`. Raise `ConfigError` for settings problems, `LLMError`
  for inference failures, `ExtractError` for unreadable files, `RuntimeError` in the source
  clients. Error texts are matched by the troubleshooting table in
  [docs/3-usage.md](../docs/3-usage.md) — e.g. "Nextcloud rejected the credentials",
  "returned N dimensions but EMBED_DIM is 768" — so keep them recognisable when editing.
- Per-item failures are logged and retried at the next sync; five consecutive failures
  abort that source (`TooManyErrors`). Optional lookups degrade with a warning instead of
  failing (Paperless checksums, tag names, query rewrite).
- **Logging**: `log = logging.getLogger("rag.<module>")` per module, `%`-style lazy args,
  one summary line per source at the end of a sync (`Stats.summary()`).
- Every module starts with `from __future__ import annotations` and full type hints.
  Docstrings explain *why* a non-obvious choice was made (paging by page number instead of
  following Paperless' `next` link, late imports in `__main__.py` so `--help` works without
  the DB driver, merged docx cells repeating) — match that style.
- Docling is imported **inside** the functions in [rag/extract.py](../rag/extract.py) and
  [rag/chunking.py](../rag/chunking.py): only the ingester reads or chunks files, and
  neither `serve` nor `--help` should pay for it. `charset_normalizer` likewise stays
  inside `_plain()`.
- **Nothing may be downloaded at run time.** Extraction uses docling's model-free PDF
  pipeline, and chunking uses the counting tokenizer in `chunking.py` instead of
  `HybridChunker`'s default Hugging Face one. Never add the `feat-chunking` extra or a
  dependency that pulls `transformers`: declare `semchunk` and `tree-sitter` directly.
- Vectors cross module boundaries as pgvector text literals produced by
  `llm.vector_literal()`.
- `requirements.txt` pins ranges with upper bounds (`>=x,<y`); add new dependencies there
  and expect a rebuild.
- Source clients (`PaperlessClient`, `NextcloudClient`) are plain classes with `close()`,
  constructed per sync. There is no plugin registry or abstract base class — a third source
  would be a new module in `rag/sources/` plus a job entry in `Syncer.run()`.

## Releasing

The version in the `x-app: &app` block of [docker-compose.yml](../docker-compose.yml)
(`image: homelab-rag:1.1`) *is* the release version: the publish workflow uses it as the
tag when its `version` input is left empty. Bumping a release means editing that line, the
commented `ghcr.io/...` line under it, and the two places in
[docs/1-implementation.md](../docs/1-implementation.md) that quote the version. The
workflow builds `linux/amd64` only and pushes with the run's `GITHUB_TOKEN`, so there are
no repository secrets to configure.

## Changing behaviour

Behaviour, defaults, log wording, CLI flags and source-link formats are user-visible
documentation. When you change any of them, update the matching guide: deployment steps in
[docs/1-implementation.md](../docs/1-implementation.md), every setting and tuning advice in
[docs/2-configuration.md](../docs/2-configuration.md), commands/maintenance/troubleshooting
in [docs/3-usage.md](../docs/3-usage.md), and the ASCII diagram plus `Layout` section in
[README.md](../README.md) when files move. Guides use tables heavily and address the reader
as "you"; keep that voice.

`.env` holds credentials and is gitignored; never commit real tokens, and keep secrets out
of log lines and error messages.
