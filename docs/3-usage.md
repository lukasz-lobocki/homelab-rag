# 3. Usage guide

Contents: [Asking questions](#asking-questions) · [Keeping the index current](#keeping-the-index-current) ·
[How duplicates are avoided](#how-duplicates-are-avoided) · [Commands](#commands) ·
[Maintenance](#maintenance) · [Troubleshooting](#troubleshooting)

## Asking questions

1. Open `http://dock.lan:3000` and start a new chat.
2. Select the model **homelab-rag**.
3. Ask in plain language, in any language your documents use.

Examples:

- "What is the notice period in my rental contract?"
- "Ile wynosiła faktura Orange za marzec 2026?"
- "Which document mentions policy number 998877?"
- "Summarise my notes about the home server backup."

What you get back:

- An answer based only on excerpts from your documents. Statements carry markers
  such as `[1]` that refer to the source list.
- A **Sources** list at the end with a link to each cited document: Paperless-ngx
  links open the document's detail page, Nextcloud links open the file in the Files
  app. A document that exists in both places is listed once, with both links.
- If nothing relevant is found, the model says so instead of guessing.

Tips:

- **Follow-up questions work.** "And when is it due?" is first rewritten into a
  full search query using the conversation, then searched.
- **Be specific.** Names, numbers, dates and distinctive words improve the search,
  because half of it matches exact words.
- **Start a new chat for a new topic.** Earlier turns influence how follow-ups are
  understood.
- **Use a normal model for general questions.** `homelab-rag` is told to answer
  only from your documents.

Limits to know about:

- Each answer is built from the best 8 excerpts (`TOP_K`), not from whole documents.
  "List all invoices from 2025" or "how many contracts do I have" will be
  incomplete; use the filters in Paperless-ngx for that kind of question.
- A new or changed document becomes searchable after the next sync, up to
  15 minutes later (`SYNC_INTERVAL_MINUTES`).
- Outlook `.msg` files in Nextcloud contribute their subject, sender, recipients,
  date and body, and are listed under their file name. Attachments are not indexed
  ([details](2-configuration.md#outlook-messages-msg)).
- Scanned PDFs stored only in Nextcloud have no text and are not searchable. Add
  them to Paperless-ngx, which runs OCR.

## Keeping the index current

The `ingester` container syncs when it starts and then every 15 minutes. You do not
need to do anything when you add, edit, move or delete documents.

| You do this | At the next sync |
| --- | --- |
| Add a file to Nextcloud or a document to Paperless-ngx | It is embedded and becomes searchable |
| Edit a file's content | The old version is replaced by the new one |
| Rename or move a Nextcloud file | Only its path is updated; nothing is embedded again |
| Change tags, correspondent or title in Paperless-ngx | Only the metadata is updated; nothing is embedded again |
| Delete a file or document | It is removed from the index |
| Nothing | A short listing of each source is compared with the index; nothing is downloaded or embedded |

Sync now instead of waiting:

```bash
docker compose exec ingester python -m rag sync
```

If the scheduled sync happens to be running at that moment, the command says so and
exits; the running sync will pick up your change.

### Deleted files

A file that disappears from its source is removed from the index at the next sync.
One safety limit applies: if more than half of a source's indexed items (and more
than 20) are missing at once, nothing is removed and a warning is logged. This
protects the index when a share is unmounted or a path is mistyped. If the removal
is intended:

```bash
docker compose exec ingester python -m rag sync --allow-mass-delete
```

### Failures

If the inference server, Nextcloud or Paperless-ngx is unreachable, the affected
items are logged as errors and tried again at the next sync. Nothing is recorded
half-done. After five failures in a row the sync of that source stops until the next run.

## How duplicates are avoided

Every file or document goes through four checks. The first one that matches ends
the processing.

| # | Check | How | Cost when it matches |
| --- | --- | --- | --- |
| 1 | Unchanged since the last sync | Paperless-ngx `modified` time, Nextcloud etag. Whole Nextcloud folders are skipped when the folder's etag is unchanged. | Nothing is downloaded |
| 2 | Same file is already indexed | MD5 and SHA-256 of the file's bytes, compared with other Nextcloud files and with the original and archive checksums Paperless-ngx keeps for each document | One download, no embedding |
| 3 | Same text is already indexed | SHA-256 of the extracted text after normalising line endings and blank lines | One download and text extraction, no embedding |
| 4 | New content | | Chunked, embedded, stored |

What this means in practice:

- **The same file in Nextcloud and in Paperless-ngx is indexed once.** The entry uses
  the Paperless-ngx text, because it went through OCR, and remembers both places.
  This works in either order: if the Nextcloud copy was indexed first, it is
  re-pointed when the Paperless-ngx document appears, and the earlier entry is removed.
- **A scanned PDF in Nextcloud becomes searchable** as soon as the same file is in
  Paperless-ngx, through the Paperless-ngx text.
- **Copies in several Nextcloud folders are indexed once.** Deleting one copy keeps
  the entry; deleting the last copy removes it.
- **Search results never show the same document twice.**
- **No files are stored.** The database keeps text chunks, vectors and the path or
  ID of each place, nothing else.

One case is not detected: a document that Paperless-ngx has converted (for example
an office file turned into PDF) while a differently formatted copy with different
bytes sits in Nextcloud. The two extracted texts usually differ slightly, so both
are indexed. Exclude the Nextcloud folder with `NEXTCLOUD_EXCLUDE` if that happens often.

Check the effect at any time:

```bash
docker compose exec ingester python -m rag status
```

```
Unique documents indexed    : 295 (895 chunks)
Source items linked to them : 304
Duplicates not embedded     : 9
Items without usable text   : 6
Last sync (UTC)             : 2026-12-02T19:45:10+00:00
  nextcloud  indexed  90
  nextcloud  skipped  6
  paperless  indexed  214
```

## Commands

Run commands in the running ingester container:

```bash
docker compose exec ingester python -m rag <command>
```

| Command | What it does |
| --- | --- |
| `status` | Counts of documents, chunks, duplicates and skipped items; time of the last sync |
| `sync` | Sync once now. Options: `--source paperless` or `--source nextcloud` to limit it, `--force` to re-read every item even if unchanged (still embeds nothing that is already indexed), `--allow-mass-delete` |
| `search "<query>" [-k N]` | Show the documents and excerpts a query retrieves, without asking the chat model |
| `ask "<question>"` | Ask a question and print the answer with sources |
| `skipped` | List items without usable text and the reason for each |
| `retry-skipped` | Make the next sync look at skipped items again, for example after raising `NEXTCLOUD_MAX_FILE_MB` |
| `reset --yes` | Delete the whole index. The next sync rebuilds it from the sources |

If the ingester is not running (for example it keeps restarting), use a one-off container instead:

```bash
docker compose run --rm ingester <command>
```

The API has two helper endpoints as well (add `-H "Authorization: Bearer <RAG_API_KEY>"` if a key is set):

```bash
curl -s "http://dock.lan:8765/v1/status"
curl -s "http://dock.lan:8765/v1/search?q=rental+contract&k=5"
```

## Maintenance

**Logs**

```bash
docker compose logs --tail 100 ingester     # sync activity and errors
docker compose logs --tail 100 rag-api      # one line per question: the question, the search query used, documents found
```

Each ingester line about a single file quotes its address in `<...>`, so you can
open it in a browser and check what the ingester saw. The address comes from
`PAPERLESS_PUBLIC_URL` / `NEXTCLOUD_PUBLIC_URL`, exactly like the **Sources**
links in answers. A Nextcloud entry indexed before file ids were recorded has no
address to quote and appears by path only.

**Backup.** The index can always be rebuilt from Nextcloud and Paperless-ngx, so a
backup only saves the time of embedding everything again:

```bash
docker compose exec pgvector pg_dump -U rag -Fc rag > rag-$(date +%F).dump
```

Restore into a running stack:

```bash
docker compose stop ingester rag-api
docker compose exec -T pgvector pg_restore -U rag -d rag --clean --if-exists < rag-2026-12-02.dump
docker compose start ingester rag-api
```

**Rebuild the index** (after changing the embedding model, or to start clean):

```bash
docker compose run --rm ingester reset --yes
docker compose restart ingester rag-api
```

**Update the stack** after changing files in this folder:

```bash
docker compose up -d --build
```

If you deploy the published image instead of building it (see
[the implementation guide](1-implementation.md#the-published-image)), update with
`docker compose pull && docker compose up -d`.

**Stop and start**

```bash
docker compose stop
docker compose start
```

## Troubleshooting

| Symptom | Likely cause | What to do |
| --- | --- | --- |
| `ingester` restarts in a loop with `missing settings: ...` | A required value in `.env` is empty | Fill it in, then `docker compose up -d` |
| Both containers stop with `the index was built with different settings` | `EMBED_MODEL`, `EMBED_DIM`, `EMBED_DOC_TEMPLATE` or `FTS_CONFIG` changed | Restore the old value, or rebuild the index (see Maintenance) |
| Log: `cannot reach http://dock.lan:4000/v1/...` or `Name or service not known` | Containers cannot resolve or reach `dock.lan` | [Name resolution](2-configuration.md#name-resolution) |
| Log: `.../embeddings returned HTTP 401` | Wrong or missing `OPENAI_API_KEY` | Correct it in `.env` |
| Log: `.../embeddings returned HTTP 400` or `404` naming the model | Model name differs on the server | Compare `EMBED_MODEL` and `CHAT_MODEL` with `curl http://dock.lan:4000/v1/models` |
| Log: `returned N dimensions but EMBED_DIM is 768` | The model's vector size is not 768 | Set `EMBED_DIM=N`, then rebuild the index |
| Log: `Paperless-ngx rejected the token` | Wrong `PAPERLESS_TOKEN` | Generate a new token in My Profile |
| Log: `Nextcloud rejected the credentials` | Wrong `NEXTCLOUD_USER` or app password | Use the user ID from the WebDAV address and a fresh app password |
| Log: `Nextcloud folder '/X/' does not exist` | Typo in `NEXTCLOUD_PATHS` (names are case-sensitive) | Correct the path |
| Log: `N of M indexed items are missing from the source. Nothing was removed` | Safety limit for mass deletion | If intended, `sync --allow-mass-delete` |
| A file is in Nextcloud but never found | Unsupported type, no text layer, too large, excluded, or hidden | `python -m rag skipped` shows files that were read but had no text; check `NEXTCLOUD_EXTENSIONS`, `NEXTCLOUD_EXCLUDE`, `NEXTCLOUD_PATHS` for the rest |
| `skipped` says `password-protected PDF` | The PDF opens only with a password | Remove the password in your PDF reader and save a copy, or exclude such files |
| `skipped` says `damaged or unreadable .docx file` (or another extension) | The file is corrupt, or is a different format saved under that extension | Open it once in its own application and save it again |
| A file changed on external storage is not picked up | Storage changed outside Nextcloud, so folder etags did not change | Set `NEXTCLOUD_FULL_SCAN=true`, or run `sync --force` |
| `homelab-rag` is missing in Open WebUI | Connection not saved, wrong URL or key | `curl http://dock.lan:8765/v1/models` from the Open WebUI host; re-check the connection |
| Open WebUI shows `inference server error: ...` | The inference server rejected or failed a request | The message contains the server's reply; also check `docker compose logs rag-api` |
| Chat titles look like answers, or answering feels slow to start | Background tasks go through `homelab-rag` | Set the **External Task Model** ([configuration guide](2-configuration.md#set-the-task-model)) |
| Follow-up questions are slow | The rewrite call runs with thinking enabled | Set `REWRITE_EXTRA_BODY` ([configuration guide](2-configuration.md#chat-qwen38-flash)), or `QUERY_REWRITE=false` |
| Answers say nothing was found although the document exists | First sync not finished, or the wording is far from the document's | `status` to check; `search "<query>"` to see what is retrieved; add distinctive words |
| Source links or the addresses in the ingester log open the wrong host | Browser reaches the services under other names | Set `PAPERLESS_PUBLIC_URL` and `NEXTCLOUD_PUBLIC_URL` |
