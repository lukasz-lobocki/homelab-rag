"""The sync engine: dedup decisions, the delete guard, and one run's shape.

The two source clients are replaced wholesale here - they have their own tests -
so what is left under test is the bookkeeping: which of the four dedup steps an
item stops at, what gets written, and when a run refuses to continue.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

import pytest

import rag.sync
from rag.chunking import normalize_text, text_hash
from rag.db import Item
from rag.extract import parse_text
from rag.sources.nextcloud import Entry
from rag.sync import TooManyErrors, _MAX_CONSECUTIVE_ERRORS, Stats, Syncer, _parse_iso, _title
from tests.doubles import FakeDatabase


class FakeLLM:
    def __init__(self):
        self.calls: list[tuple[str, list[str]]] = []

    def embed_documents(self, title: str, chunks: list[str]) -> list[list[float]]:
        self.calls.append((title, list(chunks)))
        return [[0.0, 0.0] for _ in chunks]

    def close(self) -> None:
        pass


def extracted(text: str):
    """What extraction hands the sync: the normalised text and its parsed document."""
    return parse_text("Faktura", text)


def item(**overrides) -> Item:
    fields = dict(source="nextcloud", source_id="42", version="etag1", title="Faktura", path="/Docs/Faktura.pdf")
    fields.update(overrides)
    return Item(**fields)


@pytest.fixture
def llm() -> FakeLLM:
    return FakeLLM()


# ---- stats ------------------------------------------------------------------


def test_summary_reports_every_counter_in_one_line(settings):
    stats = Stats(listed=10, unchanged=4, new=2, chunks=7, same_file=1, same_text=1, refreshed=1, skipped=1, removed=1, errors=1)
    assert stats.summary() == (
        "10 listed, 4 unchanged, 2 new (7 chunks embedded), 2 duplicates linked, 1 metadata updates, "
        "1 without text, 1 removed, 1 errors"
    )


def test_both_kinds_of_duplicate_are_counted_together(settings):
    assert "0 duplicates linked" in Stats().summary()


# ---- timestamps -------------------------------------------------------------


def test_parse_iso_accepts_the_formats_the_sources_send():
    assert _parse_iso("2024-03-02T10:00:00Z") == datetime(2024, 3, 2, 10, tzinfo=timezone.utc)
    assert _parse_iso("2024-03-02T10:00:00+01:00") == datetime(2024, 3, 2, 9, tzinfo=timezone.utc)


def test_parse_iso_assumes_utc_for_a_naive_timestamp():
    assert _parse_iso("2024-03-02 10:00:00").tzinfo == timezone.utc


def test_parse_iso_returns_none_instead_of_raising():
    assert _parse_iso("") is None
    assert _parse_iso(None) is None
    assert _parse_iso("yesterday") is None


# ---- titles -----------------------------------------------------------------


def test_title_is_the_file_name_without_its_extension():
    assert _title("/Documents/Faktura 2.pdf") == "Faktura 2"


def test_title_falls_back_to_the_whole_path_when_the_name_is_empty():
    assert _title("/Documents/archive/") == "/Documents/archive/", "a folder path has no name to take"


# ---- indexing text ----------------------------------------------------------


def test_text_shorter_than_the_minimum_is_stored_as_skipped(make_settings, llm):
    settings = make_settings(MIN_TEXT_CHARS="50")
    db = FakeDatabase(settings)
    syncer = Syncer(settings, db, llm)
    stats = Stats()

    assert syncer._index_text(stats, item(), extracted("krótki"), ["md5"], None) is None
    assert stats.skipped == 1
    assert db.added("upsert_location") == [("42", None, "skipped", None, "no extractable text", ["md5"])]
    assert llm.calls == [], "nothing is embedded for text nobody can search"


def test_new_text_is_chunked_embedded_and_linked(make_settings, llm):
    settings = make_settings(MIN_TEXT_CHARS="5")
    db = FakeDatabase(settings)
    syncer = Syncer(settings, db, llm)
    stats = Stats()

    document_id = syncer._index_text(stats, item(), extracted("Ala ma kota i pies ma kość."), [], None)

    assert document_id is not None
    assert (stats.new, stats.chunks, stats.same_text) == (1, 1, 0)
    (title, chunks), = llm.calls
    assert title == "Faktura"
    created = db.added("create_document")
    assert len(created) == 1 and created[0][1] == "Faktura"
    assert db.added("upsert_location")[0][:5] == ("42", document_id, "indexed", "new", None)


def test_identical_text_links_to_the_existing_document_without_embedding(settings, llm):
    text = normalize_text("Ala ma kota i pies ma kość.")
    db = FakeDatabase(settings, documents={text_hash(text): 7})
    syncer = Syncer(settings, db, llm)
    stats = Stats()

    assert syncer._index_text(stats, item(), extracted(text), [], None) == 7
    assert (stats.new, stats.same_text, stats.refreshed) == (0, 1, 0)
    assert llm.calls == [], "the second copy of a text is never embedded"
    assert db.added("upsert_location")[0][:4] == ("42", 7, "indexed", "same_text")


def test_both_sources_chunk_the_parsed_document_not_the_raw_text(make_settings, llm):
    """The chunker sees structure, so a heading ends up in front of its own text."""
    settings = make_settings(MIN_TEXT_CHARS="5")
    db = FakeDatabase(settings)
    syncer = Syncer(settings, db, llm)

    paperless = StubPaperless()
    paperless.document = {"title": "Faktura", "content": "# Faktura VAT\n\nDo zaplaty 100 zl."}
    syncer._process_paperless(Stats(), paperless, "12", "v1", None)
    assert llm.calls[-1][1] == ["Faktura VAT\nDo zaplaty 100 zl."]

    syncer._process_nextcloud(
        Stats(), StubNextcloud("# Notatka\n\nKupic chleb.\n".encode()), entry(), "4711", None
    )
    assert llm.calls[-1][1] == ["Notatka\nKupic chleb."]


def test_a_paperless_document_without_ocr_text_is_skipped_not_an_error(make_settings, llm):
    settings = make_settings(MIN_TEXT_CHARS="5")
    db = FakeDatabase(settings)
    syncer = Syncer(settings, db, llm)
    stats = Stats()

    blank = StubPaperless()
    blank.document = {"title": "Skan", "content": ""}
    syncer._process_paperless(stats, blank, "13", "v1", None)

    assert stats.errors == 0 and stats.skipped == 1
    assert db.added("upsert_location")[-1][:5] == ("13", None, "skipped", None, "no extractable text")


def test_an_unchanged_document_refreshes_metadata_only(settings, llm):
    text = normalize_text("Ala ma kota i pies ma kość.")
    digest = text_hash(text)
    db = FakeDatabase(settings, documents={digest: 7})
    syncer = Syncer(settings, db, llm)
    stats = Stats()
    previous = {"document_id": 7, "link": "new", "id": 3}

    assert syncer._index_text(stats, item(), extracted(text), [], previous) == 7
    assert (stats.new, stats.same_text, stats.refreshed) == (0, 0, 1)
    assert db.added("upsert_location")[0][:4] == ("42", 7, "indexed", "new"), "keeps the original link reason"


# ---- the delete guard -------------------------------------------------------


def locations(count: int, missing: int) -> list[dict]:
    """`missing` of `count` stored locations are no longer reported by the source."""
    rows = [{"id": i, "source_id": f"id{i}", "path": f"/Docs/f{i}.pdf"} for i in range(count)]
    for row in rows[:missing]:
        row["source_id"] = f"gone{row['id']}"
    return rows


def still_there(rows: list[dict]) -> set[str]:
    return {r["source_id"] for r in rows if not r["source_id"].startswith("gone")}


def remove(syncer, stats, rows, seen, pruned=(), allow_mass_delete=False):
    syncer.db.list_locations = lambda source: rows
    syncer._remove_missing(stats, "nextcloud", seen, list(pruned), allow_mass_delete)


def test_nothing_is_removed_when_every_location_was_seen(settings):
    db = FakeDatabase(settings)
    stats = Stats()
    rows = locations(10, 0)
    remove(Syncer(settings, db, FakeLLM()), stats, rows, still_there(rows))
    assert db.added("delete_locations") == []
    assert stats.removed == 0


def test_a_handful_of_missing_items_is_removed_quietly(settings):
    db = FakeDatabase(settings)
    stats = Stats()
    rows = locations(30, 3)
    remove(Syncer(settings, db, FakeLLM()), stats, rows, still_there(rows))
    assert db.deleted == [0, 1, 2]
    assert stats.removed == 3


def test_a_mass_deletion_is_refused(settings):
    db = FakeDatabase(settings)
    stats = Stats()
    rows = locations(40, 30)
    remove(Syncer(settings, db, FakeLLM()), stats, rows, still_there(rows))
    assert db.deleted == [], "a wrong NEXTCLOUD_PATHS must not empty the index"
    assert stats.removed == 0


def test_the_guard_also_needs_more_than_twenty_items(make_settings):
    settings = make_settings(MAX_DELETE_RATIO="0.01")
    db = FakeDatabase(settings)
    rows = locations(30, 20)
    remove(Syncer(settings, db, FakeLLM()), Stats(), rows, still_there(rows))
    assert len(db.deleted) == 20, "twenty removals is still an ordinary day"


def test_the_guard_also_needs_to_be_over_the_ratio(make_settings):
    settings = make_settings(MAX_DELETE_RATIO="0.9")
    db = FakeDatabase(settings)
    rows = locations(100, 30)
    remove(Syncer(settings, db, FakeLLM()), Stats(), rows, still_there(rows))
    assert db.deleted != [], "30 of 100 is well within MAX_DELETE_RATIO"


def test_allow_mass_delete_overrides_the_guard(settings):
    db = FakeDatabase(settings)
    rows = locations(40, 30)
    remove(Syncer(settings, db, FakeLLM()), Stats(), rows, still_there(rows), allow_mass_delete=True)
    assert len(db.deleted) == 30


def test_locations_in_pruned_folders_are_not_considered_missing(settings):
    db = FakeDatabase(settings)
    rows = [
        {"id": 1, "source_id": "a", "path": "/Docs/old/f.pdf"},
        {"id": 2, "source_id": "b", "path": "/Docs/x.pdf"},
        {"id": 3, "source_id": "c", "path": "/Docs/y.pdf"},
    ]
    stats = Stats()
    remove(Syncer(settings, db, FakeLLM()), stats, rows, {"b"}, pruned=["/Docs/old/"])
    assert db.deleted == [3], "the untouched folder is spared, the vanished file is not"


def test_a_location_without_a_path_can_still_be_removed(settings):
    db = FakeDatabase(settings)
    rows = [{"id": 1, "source_id": "a", "path": None}]
    remove(Syncer(settings, db, FakeLLM()), Stats(), rows, set(), pruned=["/Docs/"])
    assert db.deleted == [1]


# ---- giving up on a source --------------------------------------------------


def test_a_failing_item_is_counted_and_the_run_continues(settings):
    db = FakeDatabase(settings)
    syncer = Syncer(settings, db, FakeLLM())
    stats = Stats()

    def boom(_stats, label):
        raise RuntimeError(f"{label} exploded")

    syncer._guarded(stats, "nextcloud /a.pdf", boom, "a")
    syncer._guarded(stats, "nextcloud /b.pdf", boom, "b")
    assert (stats.errors, syncer._consecutive_errors) == (2, 2)


def test_five_failures_in_a_row_abort_the_source(settings):
    db = FakeDatabase(settings)
    syncer = Syncer(settings, db, FakeLLM())
    stats = Stats()

    def always_fails(_stats):
        raise RuntimeError("server unhappy")

    with pytest.raises(TooManyErrors, match=f"{_MAX_CONSECUTIVE_ERRORS} items failed in a row"):
        for _ in range(_MAX_CONSECUTIVE_ERRORS):
            syncer._guarded(stats, "paperless 1", always_fails)


def test_one_success_resets_the_failure_counter(settings):
    db = FakeDatabase(settings)
    syncer = Syncer(settings, db, FakeLLM())
    stats = Stats()

    def fails(_stats):
        raise RuntimeError("nope")

    syncer._guarded(stats, "x", fails)
    syncer._guarded(stats, "x", lambda _stats: None)
    assert syncer._consecutive_errors == 0
    assert stats.errors == 1


# ---- one run ----------------------------------------------------------------


class RecordingSyncer(Syncer):
    """A Syncer whose sources are replaced by markers."""

    def __init__(self, settings, db, llm=None):
        super().__init__(settings, db, llm or FakeLLM())
        self.order: list[str] = []

    def _sync_paperless(self, stats, force, allow_mass_delete):
        self.order.append("paperless")
        stats.listed = 1

    def _sync_nextcloud(self, stats, force, allow_mass_delete):
        self.order.append("nextcloud")
        stats.listed = 2


def test_a_run_is_skipped_while_another_sync_holds_the_lock(settings):
    db = FakeDatabase(settings, lock_available=False)
    syncer = RecordingSyncer(settings, db)
    assert syncer.run() is None
    assert syncer.order == []
    assert "release_sync_lock" not in db.names(), "the lock was never ours to release"


def test_both_enabled_sources_run_paperless_first(settings):
    db = FakeDatabase(settings)
    syncer = RecordingSyncer(settings, db)
    results = syncer.run()
    assert syncer.order == ["paperless", "nextcloud"], "Nextcloud copies must find the Paperless text"
    assert list(results) == ["paperless", "nextcloud"]


def test_a_source_filter_leaves_the_other_alone(settings):
    db = FakeDatabase(settings)
    syncer = RecordingSyncer(settings, db)
    syncer.run(sources=["nextcloud"])
    assert syncer.order == ["nextcloud"]


def test_a_disabled_source_is_not_run(make_settings):
    settings = make_settings(PAPERLESS_ENABLED="false")
    db = FakeDatabase(settings)
    syncer = RecordingSyncer(settings, db)
    assert list(syncer.run()) == ["nextcloud"]


def test_a_source_that_raises_is_reported_but_does_not_stop_the_run(settings):
    class Exploding(RecordingSyncer):
        def _sync_paperless(self, stats, force, allow_mass_delete):
            self.order.append("paperless")
            raise RuntimeError("Paperless-ngx rejected the token (check PAPERLESS_TOKEN)")

    db = FakeDatabase(settings)
    syncer = Exploding(settings, db)
    results = syncer.run()
    assert results["paperless"].errors == 1
    assert syncer.order == ["paperless", "nextcloud"], "the other source still gets its turn"


def test_a_run_always_finishes_with_gc_meta_and_the_lock(settings):
    db = FakeDatabase(settings)
    RecordingSyncer(settings, db).run()
    names = db.names()
    assert names.index("gc_documents") < names.index("set_meta")
    assert db.meta.get("last_sync"), "the API shows the last successful sync from this value"
    assert names[-1] == "release_sync_lock"


def test_the_lock_is_released_even_when_both_sources_explode(settings):
    db = FakeDatabase(settings)

    class Exploding(RecordingSyncer):
        def _sync_paperless(self, stats, force, allow_mass_delete):
            raise RuntimeError("boom")

        def _sync_nextcloud(self, stats, force, allow_mass_delete):
            raise RuntimeError("boom")

    RecordingSyncer(settings, db).run()
    assert db.names()[-1] == "release_sync_lock"


# ---- nextcloud scope fingerprint --------------------------------------------


def test_the_scope_fingerprint_changes_with_the_settings_that_select_files(settings, make_settings):
    db = FakeDatabase(settings)
    before = Syncer(settings, db, FakeLLM())._nextcloud_fingerprint()
    changed = make_settings(NEXTCLOUD_EXTENSIONS="txt")
    after = Syncer(changed, db, FakeLLM())._nextcloud_fingerprint()
    assert after != before
    assert Syncer(settings, db, FakeLLM())._nextcloud_fingerprint() == before, "it is stable across runs"


def test_the_fingerprint_ignores_credentials_and_scheduling(settings, make_settings):
    db = FakeDatabase(settings)
    same = make_settings(NEXTCLOUD_APP_PASSWORD="other", SYNC_INTERVAL_MINUTES="999")
    assert Syncer(same, db, FakeLLM())._nextcloud_fingerprint() == Syncer(settings, db, FakeLLM())._nextcloud_fingerprint()


# ---- every word about one file quotes its address ---------------------------


class StubPaperless:
    """Stands in for :class:`rag.sources.paperless.PaperlessClient`."""

    def __init__(self, **overrides):
        self.document = {"title": "Faktura 2/2024", "content": "Ala ma kota i pies ma kość."}
        self.document.update(overrides)
        self.closed = False

    def list_versions(self):
        yield "12", "2024-03-02T10:00:00Z"

    def get_document(self, document_id):
        return self.document

    def names(self, kind):
        return {}

    def get_checksums(self, document_id):
        return ["md5"]

    def close(self) -> None:
        self.closed = True


class StubNextcloud:
    """Stands in for :class:`rag.sources.nextcloud.NextcloudClient`."""

    def __init__(self, data: bytes = b""):
        self.data = data

    def download(self, path, max_bytes):
        return self.data


def entry(**overrides):
    fields = dict(
        path="/Dokumenty/note.md",
        is_dir=False,
        etag="etag1",
        fileid="4711",
        size=9,
        modified=None,
        content_type="text/markdown",
    )
    fields.update(overrides)
    return Entry(**fields)


def test_a_location_is_labelled_with_its_address(make_settings):
    settings = make_settings(
        PAPERLESS_PUBLIC_URL="https://docs.example",
        NEXTCLOUD_PUBLIC_URL="https://cloud.example",
    )
    syncer = Syncer(settings, FakeDatabase(settings), FakeLLM())
    assert syncer._where("paperless", "12") == "paperless 12 <https://docs.example/documents/12/details>"
    assert syncer._where("nextcloud", "4711", "/Dokumenty/note.md") == (
        "nextcloud /Dokumenty/note.md <https://cloud.example/index.php/f/4711>"
    )


def test_a_location_without_a_derivable_address_is_labelled_by_name_only(make_settings):
    """A Nextcloud row stored before file ids were recorded has no address to quote."""
    settings = make_settings(NEXTCLOUD_PUBLIC_URL="https://cloud.example")
    syncer = Syncer(settings, FakeDatabase(settings), FakeLLM())
    assert syncer._where("nextcloud", "/Dokumenty/note.md") == "nextcloud /Dokumenty/note.md"


def test_indexing_a_file_logs_its_address(make_settings, caplog):
    settings = make_settings(MIN_TEXT_CHARS="5", PAPERLESS_PUBLIC_URL="https://docs.example")
    syncer = Syncer(settings, FakeDatabase(settings), FakeLLM())

    with caplog.at_level(logging.INFO, logger="rag.sync"):
        syncer._index_text(
            Stats(), item(source="paperless", source_id="12", path=None), extracted("Ala ma kota."), [], None
        )

    assert "paperless 12 <https://docs.example/documents/12/details>: indexed 'Faktura' (1 chunks)" in caplog.text


def test_a_second_copy_of_the_same_text_logs_its_address(make_settings, llm, caplog):
    settings = make_settings(MIN_TEXT_CHARS="5", PAPERLESS_PUBLIC_URL="https://docs.example")
    db = FakeDatabase(settings)
    text = normalize_text("Ala ma kota i pies ma kość.")
    db.documents[text_hash(text)] = 99
    syncer = Syncer(settings, db, llm)

    with caplog.at_level(logging.INFO, logger="rag.sync"):
        syncer._index_text(Stats(), item(source="paperless", source_id="12", path=None), extracted(text), [], None)

    assert "paperless 12 <https://docs.example/documents/12/details>:" in caplog.text
    assert "same text as an indexed document; linked" in caplog.text


def test_an_unreadable_file_is_logged_with_its_address(make_settings, caplog):
    settings = make_settings(NEXTCLOUD_PUBLIC_URL="https://cloud.example")
    syncer = Syncer(settings, FakeDatabase(settings), FakeLLM())

    with caplog.at_level(logging.INFO, logger="rag.sync"):
        syncer._process_nextcloud(
            Stats(), StubNextcloud(b"\x00\x01"), entry(path="/Dokumenty/binary.zip"), "4711", None
        )

    assert "nextcloud /Dokumenty/binary.zip <https://cloud.example/index.php/f/4711>: skipped" in caplog.text


def test_a_file_matching_an_indexed_one_is_logged_with_its_address(make_settings, caplog):
    settings = make_settings(NEXTCLOUD_PUBLIC_URL="https://cloud.example")
    db = FakeDatabase(settings, checksum_match=99)
    syncer = Syncer(settings, db, FakeLLM())

    with caplog.at_level(logging.INFO, logger="rag.sync"):
        syncer._process_nextcloud(Stats(), StubNextcloud(b"text"), entry(), "4711", None)

    assert "nextcloud /Dokumenty/note.md <https://cloud.example/index.php/f/4711>: same file is already indexed" in (
        caplog.text
    )


def test_a_failing_item_is_logged_with_its_address(make_settings, caplog, monkeypatch):
    class Exploding(StubPaperless):
        def get_document(self, document_id):
            raise RuntimeError("Paperless-ngx returned HTTP 500")

    settings = make_settings(PAPERLESS_PUBLIC_URL="https://docs.example")
    client = Exploding()
    monkeypatch.setattr(rag.sync, "PaperlessClient", lambda s: client)
    syncer = Syncer(settings, FakeDatabase(settings), FakeLLM())

    with caplog.at_level(logging.ERROR, logger="rag.sync"):
        syncer._sync_paperless(Stats(), force=False, allow_mass_delete=False)

    assert "paperless 12 <https://docs.example/documents/12/details>: RuntimeError: Paperless-ngx" in caplog.text
