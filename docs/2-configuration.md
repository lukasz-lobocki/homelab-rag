# 2. Configuration guide

All settings live in `.env` next to `docker-compose.yml`. After editing it, apply
the change with:

```bash
docker compose up -d
```

Values containing `$`, `#`, quotes or spaces must be wrapped in single quotes,
for example `NEXTCLOUD_APP_PASSWORD='a$b#c'`.

Contents: [Settings reference](#settings-reference) · [Open WebUI](#open-webui) ·
[Choosing what Nextcloud indexes](#choosing-what-nextcloud-indexes) ·
[Models](#models) · [Search tuning](#search-tuning) ·
[Name resolution](#name-resolution) · [Security](#security)

## Settings reference

### Database

| Setting | Default | Meaning |
| --- | --- | --- |
| `POSTGRES_PASSWORD` | none, required | Password of the `rag` database user. It is set when the database volume is first created; changing it later in `.env` alone does not change it in the database. |

Host, port, database and user (`pgvector`, `5432`, `rag`, `rag`) are fixed in `docker-compose.yml`.

### Inference server

| Setting | Default | Meaning |
| --- | --- | --- |
| `OPENAI_BASE_URL` | `http://dock.lan:4000/v1` | Base URL of the OpenAI-compatible server, including `/v1`. |
| `OPENAI_API_KEY` | empty | Sent as `Authorization: Bearer ...`. Leave empty if the server has no key. |
| `EMBED_MODEL` | `embed-gemma:300m` | Embedding model name as the server lists it. |
| `EMBED_DIM` | `768` | Vector length the model returns. |
| `EMBED_BATCH_SIZE` | `16` | Chunks sent per embedding request. Lower it if the server runs out of memory. |
| `EMBED_QUERY_TEMPLATE` | `task: search result \| query: {text}` | Wrapper around a search query before embedding. |
| `EMBED_DOC_TEMPLATE` | `title: {title} \| text: {text}` | Wrapper around a document chunk before embedding. |
| `CHAT_MODEL` | `Qwen3.8-Flash` | Model that writes the answers. |
| `CHAT_EXTRA_BODY` | empty | JSON object merged into every answer request. |
| `REWRITE_EXTRA_BODY` | empty | JSON object merged into the query-rewrite request (follow-up questions only). |
| `LLM_TIMEOUT_SECONDS` | `300` | Read timeout for inference requests. |
| `LLM_USER_AGENT` | `homelab-rag/<version>` | Sent as `User-Agent` on every request to the inference server, with the container's role added in brackets: `(ingester)` while syncing, `(api)` while answering. Change it only if your server groups or filters requests by client. |

`EMBED_MODEL`, `EMBED_DIM`, `EMBED_DOC_TEMPLATE` and `FTS_CONFIG` are built into the
stored index. If you change one, both containers stop with a message that names the
difference. Either restore the old value or rebuild the index:

```bash
docker compose run --rm ingester reset --yes
docker compose up -d
```

### Paperless-ngx

| Setting | Default | Meaning |
| --- | --- | --- |
| `PAPERLESS_ENABLED` | `true` | Set `false` to skip this source. |
| `PAPERLESS_URL` | `http://dock.lan:8081` | Address the ingester uses. |
| `PAPERLESS_PUBLIC_URL` | same as `PAPERLESS_URL` | Address used in the source links in answers and in the ingester log lines, if your browser reaches Paperless-ngx under a different name. |
| `PAPERLESS_TOKEN` | none, required | API token. The ingester sees exactly the documents this user can view. |
| `PAPERLESS_FETCH_CHECKSUMS` | `true` | Reads each document's file checksums so the same file in Nextcloud is recognised. Set `false` if the two never share files; this saves one request per new or changed document. |
| `PAPERLESS_API_VERSION` | empty | Pins the REST API version (`Accept: ...; version=N`). Leave empty unless your Paperless-ngx version requires it. |

### Nextcloud

| Setting | Default | Meaning |
| --- | --- | --- |
| `NEXTCLOUD_ENABLED` | `true` | Set `false` to skip this source. |
| `NEXTCLOUD_URL` | `http://dock.lan:8780` | Address the ingester uses. |
| `NEXTCLOUD_PUBLIC_URL` | same as `NEXTCLOUD_URL` | Address used in the source links in answers and in the ingester log lines. |
| `NEXTCLOUD_USER` | none, required | User ID from the WebDAV address. |
| `NEXTCLOUD_APP_PASSWORD` | none, required | App password of that user. |
| `NEXTCLOUD_PATHS` | `/` | Comma-separated folders to index, with everything below them. |
| `NEXTCLOUD_EXTENSIONS` | `.txt,.md,.markdown,.rst,.org,.pdf,.docx,.odt,.msg` | File types to index. |
| `NEXTCLOUD_EXCLUDE` | empty | Comma-separated glob patterns matched against the full path. |
| `NEXTCLOUD_MAX_FILE_MB` | `50` | Larger files are skipped. |
| `NEXTCLOUD_FULL_SCAN` | `false` | `true` opens every folder on every sync instead of skipping unchanged ones. |

### Ingestion

| Setting | Default | Meaning |
| --- | --- | --- |
| `SYNC_INTERVAL_MINUTES` | `15` | Pause between two syncs. |
| `CHUNK_MAX_TOKENS` | `500` | How much goes into one indexed piece, counted in tokens (about three characters each). Applies to documents indexed from now on; run `reset` to re-chunk everything. |
| `MIN_TEXT_CHARS` | `20` | Documents with less text are recorded as "without text". |
| `MAX_DELETE_RATIO` | `0.5` | Safety limit: if more than this share of a source's items (and more than 20) vanish at once, nothing is removed. See [usage guide](3-usage.md#deleted-files). |
| `FTS_CONFIG` | `simple` | PostgreSQL text search configuration for the keyword half of the search. |

### RAG API

| Setting | Default | Meaning |
| --- | --- | --- |
| `RAG_API_PORT` | `8765` | Port on the Docker host. |
| `RAG_API_KEY` | empty | If set, clients must send it as their API key. |
| `RAG_MODEL_NAME` | `homelab-rag` | Model name shown in Open WebUI. |
| `TOP_K` | `8` | Excerpts given to the chat model per question. |
| `CANDIDATES` | `40` | Excerpts each half of the search (vector, keyword) contributes before merging. |
| `RRF_K` | `60` | Constant of the rank fusion formula. Rarely needs changing. |
| `MAX_CONTEXT_CHARS` | `16000` | Upper limit for the total excerpt text per question. |
| `QUERY_REWRITE` | `true` | Follow-up questions are first rewritten into a standalone search query. |
| `SHOW_SOURCES` | `true` | Appends the list of source links to each answer. |
| `SYSTEM_PROMPT` | built in | Replaces the instructions given to the chat model. |
| `PASSTHROUGH_PREFIX` | `### Task:` | Messages starting with this text skip the document search. See [Open WebUI](#open-webui). |
| `LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING` or `ERROR`. |

## Open WebUI

### Add the connection

1. **Admin Panel > Settings > Connections**.
2. Under **Manage OpenAI API Connections** click **Add Connection**.
3. **URL**: `http://dock.lan:8765/v1` (use your `RAG_API_PORT` if you changed it).
4. **API Key**: the value of `RAG_API_KEY`. Leave it empty if you did not set one.
5. **Model IDs**: leave empty; the model `homelab-rag` is discovered automatically.
6. **Verify Connection**, then **Save**.

If Open WebUI runs in Docker and cannot resolve `dock.lan`, use
`http://host.docker.internal:8765/v1` instead (when both run on the same host),
or the host's IP address.

### Set the task model

Open WebUI runs background requests for chat titles, tags, follow-up suggestions
and autocomplete. By default they go to the model of the current chat, which here
would be `homelab-rag`.

1. **Admin Panel > Settings > Interface**, section **Tasks**.
2. Set **External Task Model** to `Qwen3.8-Flash` (it must already be available in
   Open WebUI through your existing connection to `http://dock.lan:4000/v1`).
3. Save.

As a fallback the API recognises Open WebUI's stock task prompts, which begin with
`### Task:`, and passes them to the chat model without searching. If you have
customised those prompts, either keep that prefix, change `PASSTHROUGH_PREFIX` to
match, or rely on the task model setting above.

Menu names can differ slightly between Open WebUI versions.

### What Open WebUI passes through

- The chat's **system prompt** is appended to the RAG instructions as "Additional
  instructions from the user".
- **Advanced parameters** such as temperature, top_p and max tokens are forwarded
  to the chat model unchanged.
- **Streaming** works; the source list arrives as the last part of the answer.
- The model's reasoning (`<think>` block or reasoning field) is passed through, and
  Open WebUI shows it as a collapsible section.

Do not attach Open WebUI **Knowledge** collections, uploaded files or **Web Search**
to chats with `homelab-rag`. Open WebUI would insert their content into your message
before it reaches the API, and that text would then be used as the search query.
Use a normal model for those features.

## Choosing what Nextcloud indexes

Limit the folders:

```ini
NEXTCLOUD_PATHS=/Documents,/Notes,/Projects/House
```

Exclude by pattern. `*` matches any characters including `/`, and patterns are
compared with the full path such as `/Documents/Archive/2019/tax.pdf`:

```ini
NEXTCLOUD_EXCLUDE=*/Archive/*,*/node_modules/*,*.draft.md
```

Files and folders whose name starts with a dot (`.git`, `.obsidian`, `.trash`)
are always ignored.

Add file types. Everything that is not listed below is read as plain text, so other
text formats can simply be added:

```ini
NEXTCLOUD_EXTENSIONS=.txt,.md,.pdf,.docx,.odt,.msg,.tex,.csv,.log
```

If you set `NEXTCLOUD_EXTENSIONS` yourself, the list replaces the default, so keep
every type you still want in it.

Changes to these three settings take effect at the next sync: newly covered files
are indexed and files that are no longer covered are removed from the index. If a
change drops more than half of the indexed Nextcloud files, the safety limit holds
the removal back; confirm it once with:

```bash
docker compose exec ingester python -m rag sync --source nextcloud --allow-mass-delete
```

### What each file type gives you

Every format below is read by [docling](https://docling-project.github.io/docling/),
which understands the internal structure of these files, so headings, tables and lists
survive into the index instead of collapsing into a stream of words.

| Type | Extensions | What is indexed |
| --- | --- | --- |
| Plain text | `.txt` `.text` `.log` `.md` `.markdown` `.rst` `.org` `.qmd` `.rmd` | The file in its own encoding, read as Markdown: headings, lists and tables become structure. Lines of one paragraph are joined. |
| PDF | `.pdf` | The text layer, in reading order. No headings or table structure. |
| Word | `.docx` `.dotx` `.docm` `.dotm` | Paragraphs, headings as `#`, tables as rows. |
| OpenDocument text | `.odt` `.ott` | Paragraphs and headings as `#`. |
| Spreadsheets | `.xlsx` `.xlsm` `.csv` `.ods` | Each sheet as a table. |
| Presentations | `.pptx` `.pptm` `.odp` | Each slide's text boxes and tables. |
| Web pages | `.html` `.htm` `.xhtml` | Visible text, with headings kept. |
| Mail | `.eml` `.msg` | Subject, sender, recipients, date and body. |
| LaTeX | `.tex` `.latex` | The document text, without the markup. |

Not supported: scanned PDFs without a text layer (add them to Paperless-ngx, which
runs OCR), legacy `.doc` and `.xls` (re-save them, or let Paperless-ngx handle them),
images, archives, and the mail formats `.pst` and `.mbox`.

Adding one of the newer types is a matter of listing it:

```ini
NEXTCLOUD_EXTENSIONS=.txt,.md,.markdown,.rst,.org,.pdf,.docx,.odt,.msg,.xlsx,.pptx,.eml,.html
```

### Outlook messages (`.msg`)

A `.msg` file contributes its subject, sender, recipients and date as well as its body,
so a message can be found by who sent it or when, not only by words the writer typed.

- **Title.** The source list shows the file name. Outlook names a saved message
  after its subject, so the title usually is the subject.
- **Attachments.** Neither their names nor their contents are indexed. Save an
  attachment to Nextcloud as its own file to make it searchable.
- **Messages without a text body** are listed by `python -m rag skipped` with the
  reason, as are files with the `.msg` extension that are not Outlook messages.

## How documents are cut into pieces

Every document - a Word file, a plain-text note, the OCR text of a Paperless-ngx
scan - is read by [docling](https://docling-project.github.io/docling/) first and cut
into pieces afterwards, so the same rules apply to all three sources:

- A piece holds at most `CHUNK_MAX_TOKENS` tokens of text. Short paragraphs and list
  items are packed together until that limit; a longer section is cut between
  sentences.
- Each piece starts with the headings it sits under, on their own lines. When only
  that piece is retrieved later, it still says what it belongs to.
- A table split over several pieces repeats its header row in each of them, so
  "100 zl" is never found without knowing which column it came from.
- A block of code is cut between lines, never inside one statement.

Nothing is downloaded for this and no model runs: the size of a piece is measured by
counting characters rather than real tokens, which is why `CHUNK_MAX_TOKENS` is a
rough budget. Where the cuts fall comes from the document itself, and that is what
decides whether an answer arrives with usable context.

Changing `CHUNK_MAX_TOKENS` affects documents indexed from now on; the containers do
not complain if you change it. To re-cut everything already in the index, rebuild it
with `docker compose run --rm ingester reset --yes` (as described under
[Inference server](#inference-server)) and let the next sync run.

## Models

### Embeddings (`embed-gemma:300m`)

EmbeddingGemma returns 768-dimensional vectors, accepts up to 2048 tokens of input
and expects a short prompt in front of the text: `task: search result | query: ...`
for queries and `title: ... | text: ...` for documents. The defaults of
`EMBED_QUERY_TEMPLATE` and `EMBED_DOC_TEMPLATE` implement that, with the document's
title in the `title` slot.

If your inference server already adds these prompts itself, turn them off here to
avoid doubling them:

```ini
EMBED_QUERY_TEMPLATE={text}
EMBED_DOC_TEMPLATE={text}
```

Changing `EMBED_DOC_TEMPLATE` requires an index rebuild (`reset`, see above).

The default `CHUNK_MAX_TOKENS` of 500 keeps every piece far below that 2048-token
limit, also for Polish text. The count is approximate on purpose: the size of a piece
is measured by its length (about three characters per token) while its *boundaries*
come from the real structure of the document - see
[how documents are cut](#how-documents-are-cut-into-pieces).

To use another embedding model, set `EMBED_MODEL` and `EMBED_DIM` (at most 2000),
adjust or disable the templates, and rebuild the index.

### Chat (`Qwen3.8-Flash`)

Qwen3.8-Flash thinks before answering by default. That is fine for answers but
slows down the small query-rewrite call made for follow-up questions. If the model
is served by vLLM or llama.cpp, thinking can be switched off for that call only:

```ini
REWRITE_EXTRA_BODY='{"chat_template_kwargs":{"enable_thinking":false}}'
```

To make answers themselves faster, lower the reasoning effort:

```ini
CHAT_EXTRA_BODY='{"reasoning_effort":"low"}'
```

Whether these fields reach the model depends on how your inference gateway is
configured. A rejected rewrite request is harmless: a warning is logged and the
search uses your message as written. A rejected `CHAT_EXTRA_BODY` shows up as an
error in the chat, so test it with `docker compose exec ingester python -m rag ask "test"`.

## Search tuning

Each question is searched two ways at once: by meaning (vector similarity) and by
words (PostgreSQL full-text search). The two result lists are merged, and the best
`TOP_K` excerpts go to the chat model.

| Symptom | Try |
| --- | --- |
| Answers miss details that are in the documents | Raise `TOP_K` to 12 and `MAX_CONTEXT_CHARS` to 24000 |
| Answers mix in unrelated documents | Lower `TOP_K` to 5 |
| Slow answers | Lower `TOP_K`; set the thinking options above |
| Long documents are cut at awkward places | Raise `CHUNK_MAX_TOKENS` to 800 (applies to newly indexed documents; `reset` to apply to all) |
| Documents are in English only | `FTS_CONFIG=english` adds stemming to the keyword search (needs `reset`) |

`FTS_CONFIG=simple` matches exact word forms and works for any language, including
mixed Polish and English. Inflected forms ("faktura" vs "fakturze") are covered by
the vector half of the search.

To see what a query retrieves without involving the chat model:

```bash
docker compose exec ingester python -m rag search "your query" -k 10
```

## Name resolution

The containers must be able to resolve `dock.lan`. Test it:

```bash
docker compose run --rm --entrypoint python ingester \
  -c "import socket; print(socket.gethostbyname('dock.lan'))"
```

If this fails, the name is probably known only to the host's `/etc/hosts`. Open
`docker-compose.yml`, find the commented `extra_hosts` block near the top, and
uncomment one line:

- `"dock.lan:host-gateway"` if this stack runs on `dock.lan` itself.
- `"dock.lan:<IP address>"` otherwise.

Then run `docker compose up -d`.

## Security

- Set `RAG_API_KEY`. Anyone who can reach port 8765 without it can query all
  indexed documents.
- To listen on one address only, change the port mapping in `docker-compose.yml`
  to, for example, `"192.168.1.10:${RAG_API_PORT:-8765}:8000"`.
- The database port is not published. The commented `ports` block under `pgvector`
  exposes it on localhost if you want to inspect the tables.
- `.env` holds credentials; keep it at `chmod 600` and out of version control
  (`.gitignore` already lists it).
- The Nextcloud app password and Paperless-ngx token are only used for reading.
  Revoke them in the respective UI to cut off access.
- This is a single-user design: everything the configured Nextcloud user and
  Paperless-ngx token can see becomes searchable through the API.
