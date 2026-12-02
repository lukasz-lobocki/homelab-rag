"""PostgreSQL + pgvector storage.

Three tables carry the index:

  documents  one row per unique document text (text_hash is unique)
  chunks     the document's chunks with their embeddings
  locations  one row per file in Nextcloud / document in Paperless-ngx,
             pointing at the document it resolved to

Several locations can point at one document. That is how the same file kept
in both Nextcloud and Paperless-ngx is embedded and searched only once.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime

import psycopg
from psycopg.rows import dict_row

from .config import Settings

log = logging.getLogger("rag.db")

_LOCK_SCHEMA = 7_411_001
_LOCK_SYNC = 7_411_002

_SCHEMA = [
    """
    CREATE TABLE IF NOT EXISTS rag_meta (
        key   text PRIMARY KEY,
        value text NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS documents (
        id         bigserial PRIMARY KEY,
        text_hash  text NOT NULL UNIQUE,
        title      text NOT NULL,
        n_chunks   integer NOT NULL,
        n_chars    integer NOT NULL,
        created_at timestamptz NOT NULL DEFAULT now()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS chunks (
        id          bigserial PRIMARY KEY,
        document_id bigint NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
        idx         integer NOT NULL,
        text        text NOT NULL,
        embedding   vector({dim}) NOT NULL,
        tsv         tsvector GENERATED ALWAYS AS (to_tsvector('{fts}'::regconfig, text)) STORED,
        UNIQUE (document_id, idx)
    )
    """,
    "CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops)",
    "CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (tsv)",
    """
    CREATE TABLE IF NOT EXISTS locations (
        id              bigserial PRIMARY KEY,
        source          text NOT NULL,
        source_id       text NOT NULL,
        version         text NOT NULL,
        document_id     bigint REFERENCES documents (id) ON DELETE SET NULL,
        status          text NOT NULL,
        link            text,
        detail          text,
        title           text NOT NULL,
        path            text,
        checksums       text[] NOT NULL DEFAULT '{{}}',
        metadata        jsonb NOT NULL DEFAULT '{{}}',
        source_modified timestamptz,
        synced_at       timestamptz NOT NULL DEFAULT now(),
        UNIQUE (source, source_id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS locations_document_id ON locations (document_id)",
    "CREATE INDEX IF NOT EXISTS locations_checksums_gin ON locations USING gin (checksums)",
    """
    CREATE TABLE IF NOT EXISTS nextcloud_folders (
        path text PRIMARY KEY,
        etag text NOT NULL
    )
    """,
]

_TABLES = ["chunks", "locations", "documents", "nextcloud_folders", "rag_meta"]


class IndexMismatch(RuntimeError):
    """The stored index was built with different embedding settings."""


@dataclass
class Item:
    """One file or document as seen in a source system."""

    source: str  # 'paperless' | 'nextcloud'
    source_id: str  # Paperless document id | Nextcloud file id
    version: str  # Paperless 'modified' | Nextcloud etag
    title: str
    path: str | None = None
    modified: datetime | None = None
    metadata: dict = field(default_factory=dict)


@dataclass
class Hit:
    chunk_id: int
    document_id: int
    idx: int
    text: str
    score: float
    similarity: float


class Database:
    def __init__(self, settings: Settings):
        self.s = settings
        self.conn: psycopg.Connection | None = None

    # ---- connection -------------------------------------------------------

    def connect(self, wait_seconds: int = 0) -> "Database":
        deadline = time.monotonic() + wait_seconds
        while True:
            try:
                self.conn = psycopg.connect(
                    **self.s.db_kwargs, autocommit=True, row_factory=dict_row, connect_timeout=10
                )
                return self
            except psycopg.OperationalError as exc:
                if time.monotonic() >= deadline:
                    raise
                log.info("waiting for the database: %s", str(exc).strip().splitlines()[-1])
                time.sleep(2)

    def close(self) -> None:
        if self.conn is not None:
            self.conn.close()
            self.conn = None

    def __enter__(self) -> "Database":
        return self if self.conn is not None else self.connect()

    def __exit__(self, *exc) -> None:
        self.close()

    def _x(self, sql: str, params=None):
        return self.conn.execute(sql, params)

    # ---- schema -----------------------------------------------------------

    def init_schema(self) -> None:
        """Create tables if needed and verify they match the embedding settings."""
        with self.conn.transaction():
            self._x("SELECT pg_advisory_xact_lock(%s::bigint)", (_LOCK_SCHEMA,))
            if not self._x("SELECT 1 AS ok FROM pg_type WHERE typname = 'vector'").fetchone():
                self._x("CREATE EXTENSION IF NOT EXISTS vector")
            for statement in _SCHEMA:
                self._x(statement.format(dim=int(self.s.embed_dim), fts=self.s.fts_config))
            stored = {r["key"]: r["value"] for r in self._x("SELECT key, value FROM rag_meta").fetchall()}
            expected = self.s.index_identity()
            changed = {k: (stored[k], v) for k, v in expected.items() if k in stored and stored[k] != v}
            if changed:
                details = "; ".join(f"{k}: index has {old!r}, settings say {new!r}" for k, (old, new) in changed.items())
                raise IndexMismatch(
                    f"the index was built with different settings ({details}). Restore the old values, "
                    "or rebuild the index with `docker compose run --rm ingester reset --yes`."
                )
            for key, value in expected.items():
                if key not in stored:
                    self.set_meta(key, value)

    def reset(self) -> None:
        with self.conn.transaction():
            self._x("SELECT pg_advisory_xact_lock(%s::bigint)", (_LOCK_SCHEMA,))
            for table in _TABLES:
                self._x(f"DROP TABLE IF EXISTS {table} CASCADE")

    def get_meta(self, key: str) -> str | None:
        row = self._x("SELECT value FROM rag_meta WHERE key = %s", (key,)).fetchone()
        return row["value"] if row else None

    def set_meta(self, key: str, value: str) -> None:
        self._x(
            "INSERT INTO rag_meta (key, value) VALUES (%s, %s) "
            "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value",
            (key, value),
        )

    def try_sync_lock(self) -> bool:
        """Session lock so that two syncs never run at once; released when the connection closes."""
        return bool(self._x("SELECT pg_try_advisory_lock(%s::bigint) AS ok", (_LOCK_SYNC,)).fetchone()["ok"])

    def release_sync_lock(self) -> None:
        self._x("SELECT pg_advisory_unlock(%s::bigint)", (_LOCK_SYNC,))

    # ---- locations --------------------------------------------------------

    def load_locations(self, source: str) -> dict[str, dict]:
        rows = self._x(
            "SELECT id, source_id, version, path, status, link, document_id FROM locations WHERE source = %s",
            (source,),
        ).fetchall()
        return {r["source_id"]: r for r in rows}

    def upsert_location(
        self,
        item: Item,
        document_id: int | None,
        status: str,
        link: str | None = None,
        detail: str | None = None,
        checksums: list[str] | None = None,
    ) -> None:
        self._x(
            """
            INSERT INTO locations (source, source_id, version, document_id, status, link, detail,
                                   title, path, checksums, metadata, source_modified, synced_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::text[], %s::jsonb, %s::timestamptz, now())
            ON CONFLICT (source, source_id) DO UPDATE SET
                version = EXCLUDED.version, document_id = EXCLUDED.document_id, status = EXCLUDED.status,
                link = EXCLUDED.link, detail = EXCLUDED.detail, title = EXCLUDED.title, path = EXCLUDED.path,
                checksums = EXCLUDED.checksums, metadata = EXCLUDED.metadata,
                source_modified = EXCLUDED.source_modified, synced_at = now()
            """,
            (
                item.source,
                item.source_id,
                item.version,
                document_id,
                status,
                link,
                detail,
                item.title,
                item.path,
                list(checksums or []),
                json.dumps(item.metadata, ensure_ascii=False, default=str),
                item.modified.isoformat() if item.modified else None,
            ),
        )

    def move_location(self, location_id: int, title: str, path: str) -> None:
        """A Nextcloud file was renamed or moved without its content changing."""
        self._x("UPDATE locations SET title = %s, path = %s WHERE id = %s", (title, path, location_id))

    def list_locations(self, source: str) -> list[dict]:
        return self._x("SELECT id, source_id, path FROM locations WHERE source = %s", (source,)).fetchall()

    def delete_locations(self, ids: list[int]) -> int:
        if not ids:
            return 0
        return self._x("DELETE FROM locations WHERE id = ANY(%s::bigint[])", (list(ids),)).rowcount

    def clear_versions(self, status: str) -> int:
        """Forget the stored version so the next sync looks at these items again."""
        return self._x("UPDATE locations SET version = '' WHERE status = %s", (status,)).rowcount

    # ---- deduplication ----------------------------------------------------

    def find_document(self, text_hash: str) -> int | None:
        row = self._x("SELECT id FROM documents WHERE text_hash = %s", (text_hash,)).fetchone()
        return row["id"] if row else None

    def find_document_by_checksums(self, checksums: list[str], source: str, source_id: str) -> int | None:
        """A document some other location with the same file bytes already resolved to.

        A Paperless-ngx match wins, because its text went through OCR.
        """
        if not checksums:
            return None
        row = self._x(
            """
            SELECT document_id FROM locations
            WHERE checksums && %s::text[] AND document_id IS NOT NULL
              AND NOT (source = %s AND source_id = %s)
            ORDER BY (source = 'paperless') DESC, id
            LIMIT 1
            """,
            (list(checksums), source, source_id),
        ).fetchone()
        return row["document_id"] if row else None

    def adopt_by_checksums(self, document_id: int, checksums: list[str]) -> int:
        """Point Nextcloud copies of a Paperless-ngx file at the Paperless document."""
        if not checksums:
            return 0
        return self._x(
            """
            UPDATE locations SET document_id = %s, status = 'indexed', link = 'same_file', detail = NULL
            WHERE source <> 'paperless' AND checksums && %s::text[]
              AND document_id IS DISTINCT FROM %s
            """,
            (document_id, list(checksums), document_id),
        ).rowcount

    def create_document(
        self, text_hash: str, title: str, chunks: list[str], vectors: list[str], n_chars: int
    ) -> int:
        with self.conn.transaction():
            document_id = self._x(
                "INSERT INTO documents (text_hash, title, n_chunks, n_chars) VALUES (%s, %s, %s, %s) RETURNING id",
                (text_hash, title, len(chunks), n_chars),
            ).fetchone()["id"]
            with self.conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO chunks (document_id, idx, text, embedding) VALUES (%s, %s, %s, %s::vector)",
                    [(document_id, i, chunk, vector) for i, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True))],
                )
        return document_id

    def gc_documents(self) -> int:
        """Remove documents (and their chunks) that no location points at any more."""
        return self._x(
            "DELETE FROM documents d WHERE NOT EXISTS (SELECT 1 FROM locations l WHERE l.document_id = d.id)"
        ).rowcount

    # ---- nextcloud folder etags --------------------------------------------

    def load_folder_etags(self) -> dict[str, str]:
        return {r["path"]: r["etag"] for r in self._x("SELECT path, etag FROM nextcloud_folders").fetchall()}

    def save_folder_etags(self, visited: dict[str, str], pruned: list[str]) -> None:
        """Keep etags of folders walked this run and of everything below folders that were skipped."""
        with self.conn.transaction():
            existing = [r["path"] for r in self._x("SELECT path FROM nextcloud_folders").fetchall()]
            gone = [p for p in existing if p not in visited and not any(p.startswith(x) for x in pruned)]
            if gone:
                self._x("DELETE FROM nextcloud_folders WHERE path = ANY(%s::text[])", (gone,))
            if visited:
                with self.conn.cursor() as cur:
                    cur.executemany(
                        "INSERT INTO nextcloud_folders (path, etag) VALUES (%s, %s) "
                        "ON CONFLICT (path) DO UPDATE SET etag = EXCLUDED.etag",
                        list(visited.items()),
                    )

    def clear_folder_etags(self) -> None:
        self._x("DELETE FROM nextcloud_folders")

    # ---- retrieval --------------------------------------------------------

    def search(self, query_vector: str, tsquery: str | None, top_k: int, candidates: int, rrf_k: int) -> list[Hit]:
        """Hybrid search: vector and keyword rankings merged with reciprocal rank fusion."""
        fts = self.s.fts_config
        legs = ["SELECT id, rnk FROM vec"]
        keyword_cte = ""
        if tsquery:
            keyword_cte = f""",
            kw AS (
                SELECT id, row_number() OVER (ORDER BY rank DESC, id) AS rnk
                FROM (
                    SELECT c.id, ts_rank_cd(c.tsv, to_tsquery('{fts}'::regconfig, %(tsq)s::text)) AS rank
                    FROM chunks c
                    WHERE c.tsv @@ to_tsquery('{fts}'::regconfig, %(tsq)s::text)
                    ORDER BY rank DESC, c.id
                    LIMIT %(n)s
                ) k
            )"""
            legs.append("SELECT id, rnk FROM kw")
        sql = f"""
            WITH vec AS (
                SELECT id, row_number() OVER (ORDER BY dist, id) AS rnk
                FROM (
                    SELECT c.id, c.embedding <=> %(q)s::vector AS dist
                    FROM chunks c
                    ORDER BY dist
                    LIMIT %(n)s
                ) v
            ){keyword_cte},
            fused AS (
                SELECT id, sum(1.0 / (%(k)s::int + rnk))::float8 AS score
                FROM ({" UNION ALL ".join(legs)}) u
                GROUP BY id
            )
            SELECT c.id, c.document_id, c.idx, c.text, f.score,
                   (1 - (c.embedding <=> %(q)s::vector))::float8 AS similarity
            FROM fused f
            JOIN chunks c ON c.id = f.id
            ORDER BY f.score DESC, c.id
            LIMIT %(top)s
        """
        params = {"q": query_vector, "n": candidates, "k": rrf_k, "top": top_k}
        if tsquery:
            params["tsq"] = tsquery
        # An HNSW scan returns at most hnsw.ef_search rows (default 40, maximum 1000).
        self._x("SELECT set_config('hnsw.ef_search', %s::text, false)", (str(min(1000, max(40, candidates))),))
        rows = self._x(sql, params).fetchall()
        return [
            Hit(r["id"], r["document_id"], r["idx"], r["text"], float(r["score"]), float(r["similarity"]))
            for r in rows
        ]

    def documents_with_locations(self, document_ids: list[int]) -> dict[int, dict]:
        if not document_ids:
            return {}
        docs = {
            r["id"]: {"title": r["title"], "locations": []}
            for r in self._x(
                "SELECT id, title FROM documents WHERE id = ANY(%s::bigint[])", (list(document_ids),)
            ).fetchall()
        }
        rows = self._x(
            """
            SELECT document_id, source, source_id, title, path, metadata, source_modified
            FROM locations
            WHERE document_id = ANY(%s::bigint[])
            ORDER BY (source = 'paperless') DESC, path NULLS LAST, id
            """,
            (list(document_ids),),
        ).fetchall()
        for row in rows:
            if row["document_id"] in docs:
                docs[row["document_id"]]["locations"].append(row)
        return docs

    # ---- reporting --------------------------------------------------------

    def stats(self) -> dict:
        by_source = self._x(
            """
            SELECT source, status, count(*)::int AS n, max(synced_at) AS last_change
            FROM locations GROUP BY source, status ORDER BY source, status
            """
        ).fetchall()
        totals = self._x(
            """
            SELECT (SELECT count(*) FROM documents)::int AS documents,
                   (SELECT count(*) FROM chunks)::int AS chunks,
                   (SELECT count(*) FROM locations WHERE document_id IS NOT NULL)::int AS indexed_locations,
                   (SELECT count(*) FROM locations WHERE document_id IS NULL)::int AS skipped_locations
            """
        ).fetchone()
        return {
            **totals,
            "duplicates_avoided": totals["indexed_locations"] - totals["documents"],
            "last_sync": self.get_meta("last_sync"),
            "sources": [
                {**r, "last_change": r["last_change"].isoformat() if r["last_change"] else None} for r in by_source
            ],
        }

    def skipped(self, limit: int = 200) -> list[dict]:
        return self._x(
            "SELECT source, source_id, title, path, detail FROM locations WHERE document_id IS NULL "
            "ORDER BY source, path NULLS LAST, title LIMIT %s",
            (limit,),
        ).fetchall()
