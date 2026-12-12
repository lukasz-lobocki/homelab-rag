"""Incremental sync of Paperless-ngx and Nextcloud into the vector database.

Nothing is embedded twice. For every file or document the sync goes through
these checks and stops at the first one that matches:

  1. Same version as last time (Paperless `modified`, Nextcloud etag)
     -> skipped without downloading anything.
  2. Same file bytes as something already indexed (checksum match, including
     a Nextcloud file that is also stored in Paperless-ngx)
     -> linked to that document; no text extraction, no embedding.
  3. Same text as an existing document (hash of the normalised text)
     -> linked to that document; no embedding.
  4. Otherwise the text is chunked, embedded and stored as a new document.

Items that disappeared from a source are unlinked, and a document is removed
once nothing points at it any more.
"""

from __future__ import annotations

import hashlib
import json
import logging
import posixpath
import time
from dataclasses import dataclass
from datetime import datetime, timezone

from .chunking import chunk_document, text_hash
from .config import Settings
from .db import Database, Item
from .extract import Extracted, ExtractError, extension, extract_text, parse_text
from .llm import LLM, vector_literal
from .sources import source_url
from .sources.nextcloud import Entry, NextcloudClient, TooLarge, WalkState
from .sources.paperless import PaperlessClient

log = logging.getLogger("rag.sync")

_MAX_CONSECUTIVE_ERRORS = 5
_DELETE_GUARD_MIN = 20


class TooManyErrors(RuntimeError):
    pass


@dataclass
class Stats:
    listed: int = 0
    unchanged: int = 0
    new: int = 0  # embedded as a new document
    same_file: int = 0  # linked by checksum, nothing embedded
    same_text: int = 0  # linked by text hash, nothing embedded
    refreshed: int = 0  # changed in the source, text identical: metadata only
    skipped: int = 0  # no usable text
    removed: int = 0
    errors: int = 0
    chunks: int = 0
    complete: bool = False  # the source was listed and processed to the end

    def summary(self) -> str:
        return (
            f"{self.listed} listed, {self.unchanged} unchanged, {self.new} new ({self.chunks} chunks embedded), "
            f"{self.same_file + self.same_text} duplicates linked, {self.refreshed} metadata updates, "
            f"{self.skipped} without text, {self.removed} removed, {self.errors} errors"
        )


def _parse_iso(value) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


class Syncer:
    def __init__(self, settings: Settings, db: Database, llm: LLM):
        self.s = settings
        self.db = db
        self.llm = llm
        self._consecutive_errors = 0

    # ---- entry point --------------------------------------------------------

    def run(
        self, sources: list[str] | None = None, force: bool = False, allow_mass_delete: bool = False
    ) -> dict[str, Stats] | None:
        """Sync the selected sources once. Returns None if another sync holds the lock."""
        if not self.db.try_sync_lock():
            log.warning("another sync is already running; skipping this run")
            return None
        results: dict[str, Stats] = {}
        try:
            # Paperless-ngx goes first so that Nextcloud copies of its files find it.
            jobs = [
                ("paperless", self.s.paperless_enabled, self._sync_paperless),
                ("nextcloud", self.s.nextcloud_enabled, self._sync_nextcloud),
            ]
            for name, enabled, job in jobs:
                if not enabled or (sources and name not in sources):
                    continue
                stats = results[name] = Stats()
                self._consecutive_errors = 0
                try:
                    job(stats, force, allow_mass_delete)
                except Exception as exc:
                    stats.errors += 1
                    log.error("%s: sync stopped early: %s", name, exc)
                log.info("%s: %s", name, stats.summary())
            orphans = self.db.gc_documents()
            if orphans:
                log.info("removed %d documents that no file points at any more", orphans)
            self.db.set_meta("last_sync", datetime.now(timezone.utc).isoformat(timespec="seconds"))
        finally:
            self.db.release_sync_lock()
        return results

    # ---- shared steps -------------------------------------------------------

    def _where(self, source: str, source_id: str, name: str = "") -> str:
        """How one item is named in the log: ``source name <address in the source>``.

        Every line about a single file quotes its address, so a line in
        `docker compose logs ingester` can be opened in a browser. It is the
        same address the **Sources** list of an answer uses. A Nextcloud row
        stored before file ids were recorded has no address to derive, so its
        name stands alone.
        """
        url = source_url(self.s, source, source_id)
        label = f"{source} {name or source_id}"
        return f"{label} <{url}>" if url else label

    def _guarded(self, stats: Stats, label: str, func, *args) -> None:
        """Run one item; a failure is logged and retried on the next sync."""
        try:
            func(stats, *args)
            self._consecutive_errors = 0
        except Exception as exc:
            stats.errors += 1
            self._consecutive_errors += 1
            log.error("%s: %s: %s", label, type(exc).__name__, exc)
            if self._consecutive_errors >= _MAX_CONSECUTIVE_ERRORS:
                raise TooManyErrors(
                    f"{_MAX_CONSECUTIVE_ERRORS} items failed in a row; giving up until the next run"
                ) from exc

    def _index_text(
        self, stats: Stats, item: Item, extracted: Extracted, checksums: list[str], previous: dict | None
    ) -> int | None:
        """Steps 3 and 4: link to a document with the same text, or embed a new one."""
        text = extracted.text
        if len(text) < self.s.min_text_chars:
            self.db.upsert_location(item, None, "skipped", None, "no extractable text", checksums)
            stats.skipped += 1
            return None
        digest = text_hash(text)
        document_id = self.db.find_document(digest)
        if document_id is None:
            chunks = chunk_document(extracted.document, self.s.chunk_max_tokens)
            vectors = [vector_literal(v) for v in self.llm.embed_documents(item.title, chunks)]
            document_id = self.db.create_document(digest, item.title, chunks, vectors, len(text))
            link = "new"
            stats.new += 1
            stats.chunks += len(chunks)
            log.info(
                "%s: indexed %r (%d chunks)",
                self._where(item.source, item.source_id, item.path or ""),
                item.title,
                len(chunks),
            )
        elif previous and previous["document_id"] == document_id:
            link = previous["link"] or "new"
            stats.refreshed += 1
        else:
            link = "same_text"
            stats.same_text += 1
            log.info(
                "%s: %r has the same text as an indexed document; linked",
                self._where(item.source, item.source_id, item.path or ""),
                item.title,
            )
        self.db.upsert_location(item, document_id, "indexed", link, None, checksums)
        return document_id

    def _remove_missing(
        self, stats: Stats, source: str, seen: set[str], pruned: list[str], allow_mass_delete: bool
    ) -> None:
        """Unlink items that are no longer in the source."""
        rows = self.db.list_locations(source)
        stale = [
            r["id"]
            for r in rows
            if r["source_id"] not in seen and not any((r["path"] or "").startswith(p) for p in pruned)
        ]
        if not stale:
            return
        if (
            not allow_mass_delete
            and len(stale) > _DELETE_GUARD_MIN
            and len(stale) > self.s.max_delete_ratio * len(rows)
        ):
            log.warning(
                "%s: %d of %d indexed items are missing from the source. Nothing was removed, in case this is a "
                "wrong path or an unmounted share. If it is intended, run `sync --allow-mass-delete`.",
                source,
                len(stale),
                len(rows),
            )
            return
        stats.removed = self.db.delete_locations(stale)

    # ---- paperless-ngx --------------------------------------------------------

    def _sync_paperless(self, stats: Stats, force: bool, allow_mass_delete: bool) -> None:
        client = PaperlessClient(self.s)
        try:
            known = self.db.load_locations("paperless")
            seen: set[str] = set()
            for document_id, version in client.list_versions():
                stats.listed += 1
                seen.add(document_id)
                previous = known.get(document_id)
                if previous and version and previous["version"] == version and not force:
                    stats.unchanged += 1
                    continue
                self._guarded(
                    stats,
                    self._where("paperless", document_id),
                    self._process_paperless,
                    client,
                    document_id,
                    version,
                    previous,
                )
            self._remove_missing(stats, "paperless", seen, [], allow_mass_delete)
            stats.complete = stats.errors == 0
        finally:
            client.close()

    def _process_paperless(
        self, stats: Stats, client: PaperlessClient, document_id: str, version: str, previous: dict | None
    ) -> None:
        doc = client.get_document(document_id)
        tags = client.names("tags")
        metadata = {
            "date": str(doc.get("created") or doc.get("created_date") or "")[:10],
            "correspondent": client.names("correspondents").get(doc.get("correspondent")),
            "document_type": client.names("document_types").get(doc.get("document_type")),
            "tags": [tags[t] for t in doc.get("tags") or [] if tags.get(t)],
            "file_name": doc.get("original_file_name"),
            "asn": doc.get("archive_serial_number"),
        }
        item = Item(
            source="paperless",
            source_id=document_id,
            version=version or str(doc.get("modified") or ""),
            title=(doc.get("title") or doc.get("original_file_name") or f"Document {document_id}").strip(),
            modified=_parse_iso(doc.get("modified")),
            metadata={k: v for k, v in metadata.items() if v},
        )
        checksums: list[str] = []
        if self.s.paperless_fetch_checksums:
            try:
                checksums = client.get_checksums(document_id)
            except RuntimeError as exc:  # the text is still indexed; only file matching is lost
                log.warning(
                    "%s: no checksums, a Nextcloud copy would not be recognised: %s",
                    self._where("paperless", document_id),
                    exc,
                )
        extracted = parse_text(item.title, doc.get("content") or "")
        resolved = self._index_text(stats, item, extracted, checksums, previous)
        if resolved is not None:
            adopted = self.db.adopt_by_checksums(resolved, checksums)
            if adopted:
                log.info(
                    "%s: %d Nextcloud copies of this file now share its index entry",
                    self._where("paperless", document_id),
                    adopted,
                )

    # ---- nextcloud ------------------------------------------------------------

    def _nextcloud_fingerprint(self) -> str:
        scope = [
            self.s.nextcloud_url,
            self.s.nextcloud_user,
            self.s.nextcloud_paths,
            self.s.nextcloud_extensions,
            self.s.nextcloud_exclude,
            self.s.nextcloud_max_file_mb,
        ]
        return hashlib.sha256(json.dumps(scope).encode("utf-8")).hexdigest()

    def _sync_nextcloud(self, stats: Stats, force: bool, allow_mass_delete: bool) -> None:
        client = NextcloudClient(self.s)
        try:
            fingerprint = self._nextcloud_fingerprint()
            full_scan = force or self.s.nextcloud_full_scan or self.db.get_meta("nextcloud_scope") != fingerprint
            known_etags = {} if full_scan else self.db.load_folder_etags()
            known = self.db.load_locations("nextcloud")
            state = WalkState()
            seen: set[str] = set()
            for entry in client.walk(known_etags, state):
                if extension(entry.path) not in self.s.nextcloud_extensions:
                    continue
                stats.listed += 1
                source_id = entry.fileid or entry.path
                seen.add(source_id)
                previous = known.get(source_id)
                if previous and entry.etag and previous["version"] == entry.etag and not force:
                    if previous["path"] != entry.path:
                        self.db.move_location(previous["id"], _title(entry.path), entry.path)
                    stats.unchanged += 1
                    continue
                self._guarded(
                    stats,
                    self._where("nextcloud", source_id, entry.path),
                    self._process_nextcloud,
                    client,
                    entry,
                    source_id,
                    previous,
                )
            if state.pruned:
                log.debug("nextcloud: %d unchanged folders were not opened", len(state.pruned))
            self._remove_missing(stats, "nextcloud", seen, state.pruned, allow_mass_delete)
            if stats.errors == 0:
                # Folder etags are saved only after a clean run. After a failed file the
                # older etags stay in place, so its folder still looks changed next time
                # and the file is retried.
                self.db.save_folder_etags(state.visited, state.pruned)
                self.db.set_meta("nextcloud_scope", fingerprint)
                stats.complete = True
        finally:
            client.close()

    def _process_nextcloud(
        self, stats: Stats, client: NextcloudClient, entry: Entry, source_id: str, previous: dict | None
    ) -> None:
        item = Item(
            source="nextcloud",
            source_id=source_id,
            version=entry.etag,
            title=_title(entry.path),
            path=entry.path,
            modified=entry.modified,
            metadata={
                "date": entry.modified.date().isoformat() if entry.modified else None,
                "size": entry.size,
                "content_type": entry.content_type,
            },
        )
        max_bytes = self.s.nextcloud_max_file_mb * 1024 * 1024
        too_large = f"larger than NEXTCLOUD_MAX_FILE_MB ({self.s.nextcloud_max_file_mb} MB)"
        if entry.size > max_bytes:
            self.db.upsert_location(item, None, "skipped", None, too_large)
            stats.skipped += 1
            return
        try:
            data = client.download(entry.path, max_bytes)
        except TooLarge:
            self.db.upsert_location(item, None, "skipped", None, too_large)
            stats.skipped += 1
            return
        checksums = [hashlib.md5(data).hexdigest(), hashlib.sha256(data).hexdigest()]

        same_file = self.db.find_document_by_checksums(checksums, "nextcloud", source_id)
        if same_file is not None:
            if previous and previous["document_id"] == same_file:
                stats.refreshed += 1
            else:
                stats.same_file += 1
                log.info("%s: same file is already indexed; linked", self._where("nextcloud", source_id, entry.path))
            self.db.upsert_location(item, same_file, "indexed", "same_file", None, checksums)
            return

        try:
            extracted = extract_text(entry.path, data)
        except ExtractError as exc:
            self.db.upsert_location(item, None, "skipped", None, str(exc), checksums)
            stats.skipped += 1
            log.info("%s: skipped (%s)", self._where("nextcloud", source_id, entry.path), exc)
            return
        self._index_text(stats, item, extracted, checksums, previous)


def _title(path: str) -> str:
    return posixpath.splitext(posixpath.basename(path))[0] or path


# ---- runners ------------------------------------------------------------------


def run_once(settings: Settings, **options) -> dict[str, Stats] | None:
    db = Database(settings).connect(wait_seconds=60)
    llm = LLM(settings, "ingester")
    try:
        db.init_schema()
        return Syncer(settings, db, llm).run(**options)
    finally:
        llm.close()
        db.close()


def run_forever(settings: Settings) -> None:
    from .db import IndexMismatch

    interval = settings.sync_interval_minutes * 60
    log.info("ingester started; syncing every %d minutes", settings.sync_interval_minutes)
    while True:
        try:
            run_once(settings)
        except IndexMismatch:
            raise
        except Exception as exc:
            log.error("sync failed: %s: %s", type(exc).__name__, exc)
        time.sleep(interval)
