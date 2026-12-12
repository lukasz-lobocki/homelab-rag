"""The command line: exit codes and the one-line errors the guides quote.

`python -m rag` is the only interface an operator uses, and the documentation
promises specific exit codes (0 ok, 1 something failed, 2 unusable input) and
that a failure is a single line rather than a traceback.
"""

from __future__ import annotations

import pytest

import rag.db as db_module
import rag.sync as sync_module
from rag.__main__ import main
from rag.sync import Stats
from tests.doubles import FakeDatabase


class CliDatabase(FakeDatabase):
    """FakeDatabase with the connection handshake the CLI performs."""

    def __init__(self, settings, **canned):
        super().__init__(settings, **canned)
        self.reset_called = False

    def connect(self, wait_seconds: int = 0):
        return self

    def init_schema(self) -> None:
        self._record("init_schema")

    def reset(self) -> None:
        self.reset_called = True

    def stats(self) -> dict:
        self._record("stats")
        return {
            "documents": 3,
            "chunks": 9,
            "indexed_locations": 4,
            "skipped_locations": 1,
            "duplicates_avoided": 1,
            "last_sync": "2024-03-02T10:00:00+00:00",
            "sources": [{"source": "paperless", "status": "indexed", "n": 4, "last_change": None}],
        }

    def skipped(self) -> list[dict]:
        self._record("skipped")
        return [{"source": "nextcloud", "path": "/Docs/scan.pdf", "title": "scan", "detail": "PDF has no text layer"}]


@pytest.fixture
def fake_db(monkeypatch):
    def install(**canned) -> CliDatabase:
        database = CliDatabase(_current_settings(), **canned)
        monkeypatch.setattr(db_module, "Database", lambda settings: database)
        return database

    return install


def _current_settings():
    from rag.config import Settings

    return Settings.from_env()


# ---- argument parsing -------------------------------------------------------


def test_help_works_without_any_configuration(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["--help"])
    assert excinfo.value.code == 0
    assert "usage: rag" in capsys.readouterr().out


def test_a_command_is_required(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main([])
    assert excinfo.value.code == 2
    assert "required" in capsys.readouterr().err


def test_an_unknown_command_is_rejected_by_the_parser():
    with pytest.raises(SystemExit) as excinfo:
        main(["frobnicate"])
    assert excinfo.value.code == 2


# ---- configuration problems -------------------------------------------------


def test_an_unusable_setting_is_reported_before_anything_connects(clean_env, capsys):
    clean_env(CHUNK_MAX_TOKENS="duzo")
    assert main(["status"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("Configuration error:")
    assert "CHUNK_MAX_TOKENS" in err


@pytest.fixture
def sources_configured(clean_env):
    """A configuration that passes the ingester's own checks."""
    clean_env(PAPERLESS_TOKEN="t", NEXTCLOUD_USER="ada", NEXTCLOUD_APP_PASSWORD="pw")


def test_a_sync_without_credentials_stops_before_touching_the_sources(
    clean_env, capsys, monkeypatch, fake_db
):
    clean_env(PAPERLESS_ENABLED="true", PAPERLESS_TOKEN="")
    monkeypatch.setattr(sync_module, "run_once", lambda *a, **k: pytest.fail("must not start a sync"))
    assert main(["sync"]) == 2
    assert "PAPERLESS_TOKEN" in capsys.readouterr().err


# ---- reset ------------------------------------------------------------------


def test_reset_demands_confirmation(fake_db, capsys):
    database = fake_db()
    assert main(["reset"]) == 2
    assert "--yes" in capsys.readouterr().err
    assert not database.reset_called


def test_reset_with_confirmation_deletes_the_index(fake_db, capsys):
    database = fake_db()
    assert main(["reset", "--yes"]) == 0
    assert database.reset_called
    assert "Index deleted" in capsys.readouterr().out


# ---- sync -------------------------------------------------------------------


def test_a_sync_blocked_by_the_lock_exits_with_one(sources_configured, monkeypatch, capsys):
    monkeypatch.setattr(sync_module, "run_once", lambda *a, **k: None)
    assert main(["sync"]) == 1, "cron and the docs rely on this to notice a stuck sync"


def test_a_sync_where_a_source_had_errors_exits_with_one(sources_configured, monkeypatch):
    stats = Stats(errors=2)
    monkeypatch.setattr(sync_module, "run_once", lambda *a, **k: {"paperless": stats})
    assert main(["sync"]) == 1


def test_a_clean_sync_exits_with_zero(sources_configured, monkeypatch):
    monkeypatch.setattr(sync_module, "run_once", lambda *a, **k: {"paperless": Stats()})
    assert main(["sync"]) == 0


def test_the_source_and_force_flags_reach_the_runner(sources_configured, monkeypatch):
    seen = {}

    def capture(*args, **kwargs):
        seen.update(kwargs)
        return {"nextcloud": Stats()}

    monkeypatch.setattr(sync_module, "run_once", capture)
    assert main(["sync", "--source", "nextcloud", "--force", "--allow-mass-delete"]) == 0
    assert seen == {"sources": ["nextcloud"], "force": True, "allow_mass_delete": True}


# ---- reporting commands -----------------------------------------------------


def test_status_prints_the_counters(fake_db, capsys):
    fake_db()
    assert main(["status"]) == 0
    out = capsys.readouterr().out
    assert "Unique documents indexed    : 3 (9 chunks)" in out
    assert "Last sync (UTC)             : 2024-03-02T10:00:00+00:00" in out
    assert "  paperless  indexed  4" in out


def test_skipped_lists_the_reason_for_each_item(fake_db, capsys):
    fake_db()
    assert main(["skipped"]) == 0
    out = capsys.readouterr().out
    assert "/Docs/scan.pdf  --  PDF has no text layer" in out
    assert "1 item(s)" in out


def test_retry_skipped_also_clears_the_folder_etags(fake_db, capsys):
    database = fake_db(folder_etags={"/Docs/": "etag"})
    assert main(["retry-skipped"]) == 0
    assert ("clear_versions", ("skipped",)) in database.calls
    assert database.folder_etags == {}, "otherwise the folder stays pruned and nothing is retried"
    assert "will be looked at again" in capsys.readouterr().out


# ---- failures ---------------------------------------------------------------


def test_an_unexpected_failure_is_one_line_not_a_traceback(fake_db, capsys, monkeypatch):
    class Broken(CliDatabase):
        def stats(self) -> dict:
            raise RuntimeError("connection refused")

    monkeypatch.setattr(db_module, "Database", lambda settings: Broken(_current_settings()))
    assert main(["status"]) == 1
    captured = capsys.readouterr()
    assert captured.err.strip() == "Error: RuntimeError: connection refused"
    assert "Traceback" not in captured.err


def test_an_index_built_with_other_settings_says_what_to_do(fake_db, capsys, monkeypatch):
    from rag.db import IndexMismatch

    class Mismatched(CliDatabase):
        def init_schema(self) -> None:
            raise IndexMismatch("EMBED_DIM changed")

    monkeypatch.setattr(db_module, "Database", lambda settings: Mismatched(_current_settings()))
    assert main(["status"]) == 2
    assert capsys.readouterr().err.strip() == "Error: EMBED_DIM changed"
