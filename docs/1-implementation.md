# 1. Implementation guide

Deploys the stack on your Docker host and gets the first documents indexed.
Plan for about 20 minutes of work, plus the time the first sync needs to embed
your documents.

## What gets deployed

| Container | Image | Role |
| --- | --- | --- |
| `pgvector` | `pgvector/pgvector:pg17` | PostgreSQL 17 with the pgvector extension. Stores text chunks, their vectors and the sync state. |
| `ingester` | built from this folder, or pulled from ghcr.io | Every 15 minutes reads Paperless-ngx and Nextcloud, embeds what is new or changed, removes what was deleted. |
| `rag-api` | same image | OpenAI-compatible endpoint on port 8765. For each question it searches the database and has the chat model answer from what it found. |

Existing services, used as they are:

| Service | Address | Used for |
| --- | --- | --- |
| Paperless-ngx | `http://dock.lan:8081` | Source of documents (read-only, REST API) |
| Nextcloud | `http://dock.lan:8780` | Source of files (read-only, WebDAV) |
| Inference server | `http://dock.lan:4000/v1` | `embed-gemma:300m` for embeddings, `Qwen3.8-Flash` for answers |
| Open WebUI | `http://dock.lan:3000` | Front end; connects to `rag-api` |

## Step 1: Check the prerequisites

On the Docker host:

```bash
docker --version && docker compose version     # Compose v2 is required
```

Check that the inference server serves both models. Replace `sk-...` with its
API key, or drop the `-H "Authorization..."` part if it has none:

```bash
curl -s http://dock.lan:4000/v1/models -H "Authorization: Bearer sk-..."

curl -s http://dock.lan:4000/v1/embeddings \
  -H "Authorization: Bearer sk-..." -H "Content-Type: application/json" \
  -d '{"model":"embed-gemma:300m","input":["test"]}' \
  | python3 -c "import sys,json; print(len(json.load(sys.stdin)['data'][0]['embedding']))"
```

The first command must list `embed-gemma:300m` and `Qwen3.8-Flash`. The second
must print `768`. If it prints another number, put that number in `EMBED_DIM`
in step 4.

## Step 2: Create read credentials

**Paperless-ngx token.** Open `http://dock.lan:8081`, click your user name (top
right) > **My Profile**. Under **API Auth Token** generate a token and copy it.

**Nextcloud app password.** Open `http://dock.lan:8780`, click your avatar >
**Personal settings** > **Security**. Under **Devices & sessions** enter a name
such as `homelab-rag`, click **Create new app password** and copy the password.

**Nextcloud user ID.** In the Files app click **Files settings** (bottom left)
and look at the WebDAV address. It ends in `/remote.php/dav/files/<user-id>/`.
That `<user-id>` is what you need; it can differ from the e-mail you log in with.

Test both from the Docker host:

```bash
curl -s -H "Authorization: Token <paperless-token>" \
  "http://dock.lan:8081/api/documents/?page_size=1" | head -c 200; echo

curl -s -o /dev/null -w "%{http_code}\n" -u "<user-id>:<app-password>" \
  -X PROPFIND -H "Depth: 0" "http://dock.lan:8780/remote.php/dav/files/<user-id>/"
```

The first must print JSON starting with `{"count":`. The second must print `207`.

## Step 3: Put the project on the Docker host

Copy this folder to the host, for example to `/opt/homelab-rag`, and work in it:

```bash
cd /opt/homelab-rag
ls        # docker-compose.yml  Dockerfile  rag/  docs/  .env.example ...
```

## Step 4: Create `.env`

```bash
cp .env.example .env
chmod 600 .env
nano .env
```

Fill in the four required values, and the inference API key if your server uses one:

```ini
POSTGRES_PASSWORD=<choose a password; letters and digits>
OPENAI_API_KEY=<inference server key, or leave empty>
PAPERLESS_TOKEN=<token from step 2>
NEXTCLOUD_USER=<user-id from step 2>
NEXTCLOUD_APP_PASSWORD=<app password from step 2>
```

Two optional decisions are worth making now:

- `NEXTCLOUD_PATHS`: the default `/` indexes every supported file in the account.
  To start smaller, list folders: `NEXTCLOUD_PATHS=/Documents,/Notes`.
- `RAG_API_KEY`: set any long random string to protect the API on your LAN, for
  example the output of `openssl rand -hex 24`. You will paste it into Open WebUI in step 8.

Everything else can stay as it is. The [configuration guide](2-configuration.md) describes every setting.

## Step 5: Build and start

```bash
docker compose up -d --build
docker compose ps
```

If you would rather download the ready-made image than build it, see
[The published image](#the-published-image) below; everything after this step is the same.

After about half a minute `pgvector` and `rag-api` show `healthy` and `ingester`
shows `running`. The database tables are created automatically on first start.

## Step 6: Watch the first sync

```bash
docker compose logs -f ingester
```

Paperless-ngx is processed first, then Nextcloud. Each new document is logged,
and each source ends with a summary line:

```
INFO rag.sync: paperless 12 <http://dock.lan:8081/documents/12/details>: indexed 'Faktura Orange marzec 2026' (2 chunks)
INFO rag.sync: paperless: 214 listed, 0 unchanged, 214 new (655 chunks embedded), 0 duplicates linked, 0 metadata updates, 0 without text, 0 removed, 0 errors
INFO rag.sync: nextcloud /Documents/skan.pdf <http://dock.lan:8780/index.php/f/4711>: same file is already indexed; linked
INFO rag.sync: nextcloud: 96 listed, 0 unchanged, 81 new (240 chunks embedded), 9 duplicates linked, 0 metadata updates, 6 without text, 0 removed, 0 errors
```

Every line about a single file quotes its address in `<...>` — the same address
the **Sources** list of an answer links to, so you can open the file the ingester
is talking about. It uses `PAPERLESS_PUBLIC_URL` / `NEXTCLOUD_PUBLIC_URL`
([configuration guide](2-configuration.md#paperless-ngx)).

The first sync takes as long as the embedding model needs for all your text.
You can stop and restart at any time; finished documents are not repeated.
Press Ctrl+C to leave the log view (the container keeps running).

If you see errors instead, go to [Troubleshooting](3-usage.md#troubleshooting).

## Step 7: Smoke test

```bash
# What is indexed?
docker compose exec ingester python -m rag status

# Retrieval only: which excerpts does a query find?
docker compose exec ingester python -m rag search "invoice electricity 2026"

# Full round trip through the chat model
docker compose exec ingester python -m rag ask "What was the amount of my last electricity invoice?"
```

Then test the HTTP endpoint the way Open WebUI will use it. Leave out the
`Authorization` header if you did not set `RAG_API_KEY`:

```bash
curl -s http://dock.lan:8765/v1/models -H "Authorization: Bearer <RAG_API_KEY>"

curl -s http://dock.lan:8765/v1/chat/completions \
  -H "Authorization: Bearer <RAG_API_KEY>" -H "Content-Type: application/json" \
  -d '{"model":"homelab-rag","messages":[{"role":"user","content":"What was the amount of my last electricity invoice?"}]}'
```

The first returns a list containing `homelab-rag`. The second returns an answer
that ends with a **Sources** list.

## Step 8: Connect Open WebUI

1. In Open WebUI open **Admin Panel > Settings > Connections**.
2. Under **Manage OpenAI API Connections** click **Add Connection**.
3. **URL**: `http://dock.lan:8765/v1`. **API Key**: the value of `RAG_API_KEY` (leave empty if you did not set one).
4. Click **Verify Connection**, then **Save**.
5. Open **Admin Panel > Settings > Interface**. In the **Tasks** section set
   **External Task Model** to `Qwen3.8-Flash`, and save.
6. Start a new chat, choose the model **homelab-rag**, and ask a question.

Step 5 keeps Open WebUI's background jobs (chat titles, tags, follow-up
suggestions) on the plain chat model, so they do not search your documents.
The [configuration guide](2-configuration.md#open-webui) has the details.

## The published image

You do not have to build the image yourself. A workflow can publish the same image to
GitHub's own Container Registry as `ghcr.io/lukasz-lobocki/homelab-rag`, so a server can
pull it instead of carrying the source tree and a build toolchain.

### One-time setup on GitHub

Nothing, if you are publishing from this repository: the workflow
([`.github/workflows/publish-ghcr.yml`](../.github/workflows/publish-ghcr.yml)) signs in
with the `GITHUB_TOKEN` that Actions hands to every run, so there is no secret to create
and no token to rotate. Two consequences worth knowing:

- The package does not exist until the first successful run. It is then created with the
  same visibility as this repository (public) and linked to it automatically, which is
  what lets anyone read the image while only workflows here can push.
- If you ever move the repository, or publish an image to the same name from the command
  line first, the link can be missing and pushes stop with a permission error. Reconnect
  it on the package page under **Manage Actions access**, adding this repository with
  *Write* role.

### Publishing

The workflow runs when you start it by hand: **Actions** →
*Publish image to ghcr.io* → **Run workflow**.

| Field | Effect |
|---|---|
| `version` left empty | Publishes the version written in `docker-compose.yml` (`image: homelab-rag:1.3.0`) |
| `version` set to `1.2` or `v1.2.3` | Publishes `<version>`; a leading `v` is dropped |
| `version` set to `1.2-rc1` | Publishes `1.2-rc1`; turn **latest** off so a pre-release does not become what `latest` means |
| **latest** ticked | Also moves `:latest` to this image |

A version has to start with numbers, otherwise the run stops with an explanation instead
of guessing. The workflow builds for `linux/amd64` only, which is what the compose file
runs; add other architectures to the `platforms:` input of the *Build and push* step if
you need them. After pushing, it starts the image it just published and checks that
`python -m rag --help` works, so a broken build cannot masquerade as a good `latest`.
Watch a run with:

```bash
gh run list --workflow=publish-ghcr.yml
gh run watch          # follows the most recent run
```

The finished run lists the tags and the digest, and shows the exact `image:` line to paste
into the compose file. You can also see the package at
`https://github.com/users/lukasz-lobocki/packages?repo_name=homelab-rag`.

Because the image is public, pulling it needs no login at all. If you make the repository
private, the package becomes private too, and the Docker host has to sign in with a
personal access token that has `read:packages`:

```bash
echo <token> | docker login ghcr.io -u <your-github-username> --password-stdin
```

### Running the published image instead of building

In `docker-compose.yml`, inside the `x-app: &app` block at the top, delete the `build: .`
line and the local `image:` line, and uncomment the one below them:

```yaml
  image: ghcr.io/lukasz-lobocki/homelab-rag:1.3.0
```

Then pull and restart:

```bash
docker compose pull
docker compose up -d
```

Both services share that definition, so this changes both at once. Put the two lines back
to go back to building locally. Note that `docker compose up -d --build` fails once no
`build:` instruction is left, and that pulling requires that version tag to exist in the
registry.

## Updating and removing

Update after changing code or `requirements.txt`:

```bash
docker compose up -d --build
```

Update to a version someone published to ghcr.io:

```bash
docker compose pull && docker compose up -d
```

Apply a changed `.env`:

```bash
docker compose up -d
```

Remove everything, including the index:

```bash
#BE CAREFUL# docker compose down -v
```

Nothing in Nextcloud or Paperless-ngx is touched by any of this; the stack only reads from them.
