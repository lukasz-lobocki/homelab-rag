"""Stand-ins for the things a unit test must not touch: HTTP and PostgreSQL.

The application talks to the outside world through exactly two kinds of object:
a ``requests.Session`` (the inference server and the two source clients) and
``rag.db.Database``. Both are attributes or constructor results, so a test can
swap them without changing any implementation code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from rag.db import Database


# ---- HTTP -------------------------------------------------------------------


@dataclass
class Call:
    """One request made through :class:`FakeHTTP`."""

    method: str
    url: str
    kwargs: dict = field(default_factory=dict)

    @property
    def json(self) -> Any:
        return self.kwargs.get("json")

    @property
    def params(self) -> dict:
        return self.kwargs.get("params") or {}

    @property
    def headers(self) -> dict:
        return self.kwargs.get("headers") or {}

    @property
    def data(self) -> bytes:
        return self.kwargs.get("data") or b""


class FakeResponse:
    """Enough of ``requests.Response`` for the code under test."""

    def __init__(
        self,
        status_code: int = 200,
        json_data: Any = None,
        text: str = "",
        content: bytes | None = None,
        lines: list[bytes] | None = None,
        blocks: list[bytes] | None = None,
    ):
        self.status_code = status_code
        self._json = json_data
        self.text = text
        self.content = content if content is not None else text.encode("utf-8")
        self.lines = lines or []
        self.blocks = blocks or []
        self.closed = False

    def json(self) -> Any:
        if self._json is None:
            raise ValueError("no JSON body")
        return self._json

    def iter_lines(self, chunk_size: int = 0):
        yield from self.lines

    def iter_content(self, chunk_size: int = 0):
        yield from self.blocks

    def close(self) -> None:
        self.closed = True

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class FakeHTTP:
    """A ``requests.Session`` replacement answering with queued responses.

    A queued exception is raised instead of returned, which is how a test feeds
    the code a connection error or a broken response.
    """

    def __init__(self, *responses: Any):
        self.responses = list(responses)
        self.calls: list[Call] = []
        self.headers: dict[str, str] = {}
        self.auth = None
        self.closed = False

    def _reply(self, method: str, url: str, **kwargs) -> Any:
        self.calls.append(Call(method, url, kwargs))
        if not self.responses:
            raise AssertionError(f"unexpected outgoing {method} {url}")
        item = self.responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    def get(self, url: str, **kwargs):
        return self._reply("GET", url, **kwargs)

    def post(self, url: str, **kwargs):
        return self._reply("POST", url, **kwargs)

    def request(self, method: str, url: str, **kwargs):
        return self._reply(method, url, **kwargs)

    def close(self) -> None:
        self.closed = True

    @property
    def remaining(self) -> int:
        return len(self.responses)


def sse(*payloads: str) -> list[bytes]:
    """Server-sent event lines for :meth:`FakeResponse.iter_lines`."""
    return [b"data: " + p.encode("utf-8") for p in payloads]


# ---- database ---------------------------------------------------------------


class FakeDatabase(Database):
    """In-memory stand-in for :class:`rag.db.Database`.

    Only the behaviour the units under test rely on is modelled: locations keyed
    by ``(source, source_id)``, documents keyed by text hash, and the sync lock.
    Every call is recorded in :attr:`calls` so a test can assert on what was and
    was not written.
    """

    def __init__(self, settings, **canned):
        super().__init__(settings)
        self.calls: list[tuple[str, tuple]] = []
        self.locations: dict[tuple[str, str], dict] = {}
        self.documents: dict[str, int] = {}
        self.folder_etags: dict[str, str] = {}
        self.meta: dict[str, str] = {}
        self.lock_available = True
        self.search_hits: list = []
        self.doc_info: dict[int, dict] = {}
        self.checksum_match: int | None = None
        self.deleted: list[int] = []
        for key, value in canned.items():
            setattr(self, key, value)

    # -- helpers for tests ---------------------------------------------------

    def add_location(self, source: str, source_id: str, **overrides) -> dict:
        row = {
            "id": len(self.locations) + 1,
            "source_id": source_id,
            "version": "",
            "path": None,
            "status": "indexed",
            "link": "new",
            "document_id": 1,
        }
        row.update(overrides)
        self.locations[(source, source_id)] = row
        return row

    def added(self, name: str) -> list[tuple]:
        return [args for method, args in self.calls if method == name]

    def names(self) -> list[str]:
        return [method for method, _args in self.calls]

    def _record(self, name: str, *args) -> None:
        self.calls.append((name, args))

    # -- locks ---------------------------------------------------------------

    def try_sync_lock(self) -> bool:
        self._record("try_sync_lock")
        return self.lock_available

    def release_sync_lock(self) -> None:
        self._record("release_sync_lock")

    # -- meta ----------------------------------------------------------------

    def get_meta(self, key: str) -> str | None:
        self._record("get_meta", key)
        return self.meta.get(key)

    def set_meta(self, key: str, value: str) -> None:
        self._record("set_meta", key, value)
        self.meta[key] = value

    # -- locations -----------------------------------------------------------

    def load_locations(self, source: str) -> dict[str, dict]:
        self._record("load_locations", source)
        return {key[1]: row for key, row in self.locations.items() if key[0] == source}

    def list_locations(self, source: str) -> list[dict]:
        self._record("list_locations", source)
        return [row for key, row in self.locations.items() if key[0] == source]

    def upsert_location(
        self,
        item,
        document_id: int | None,
        status: str,
        link: str | None = None,
        detail: str | None = None,
        checksums: list[str] | None = None,
    ) -> None:
        self._record("upsert_location", item.source_id, document_id, status, link, detail, list(checksums or []))
        self.locations[(item.source, item.source_id)] = {
            "id": len(self.locations) + 1,
            "source_id": item.source_id,
            "version": item.version,
            "path": item.path,
            "status": status,
            "link": link,
            "document_id": document_id,
            "detail": detail,
            "checksums": list(checksums or []),
        }

    def move_location(self, location_id: int, title: str, path: str) -> None:
        self._record("move_location", location_id, title, path)
        for row in self.locations.values():
            if row["id"] == location_id:
                row["path"] = path
                row["title"] = title

    def delete_locations(self, ids: list[int]) -> int:
        self._record("delete_locations", list(ids))
        self.deleted.extend(ids)
        return len(ids)

    def clear_versions(self, status: str) -> int:
        self._record("clear_versions", status)
        return 0

    # -- deduplication -------------------------------------------------------

    def find_document(self, text_hash: str) -> int | None:
        self._record("find_document", text_hash)
        return self.documents.get(text_hash)

    def find_document_by_checksums(self, checksums: list[str], source: str, source_id: str) -> int | None:
        self._record("find_document_by_checksums", list(checksums), source, source_id)
        return self.checksum_match

    def adopt_by_checksums(self, document_id: int, checksums: list[str]) -> int:
        self._record("adopt_by_checksums", document_id, list(checksums))
        return 0

    def create_document(self, text_hash: str, title: str, chunks: list[str], vectors: list[str], n_chars: int) -> int:
        self._record("create_document", text_hash, title, list(chunks), list(vectors), n_chars)
        assert len(chunks) == len(vectors), "every chunk needs a vector"
        document_id = self.documents[text_hash] = len(self.documents) + 100
        return document_id

    def gc_documents(self) -> int:
        self._record("gc_documents")
        return 0

    # -- folder etags --------------------------------------------------------

    def load_folder_etags(self) -> dict[str, str]:
        self._record("load_folder_etags")
        return dict(self.folder_etags)

    def save_folder_etags(self, visited: dict[str, str], pruned: list[str]) -> None:
        self._record("save_folder_etags", dict(visited), list(pruned))
        self.folder_etags.update(visited)

    def clear_folder_etags(self) -> None:
        self._record("clear_folder_etags")
        self.folder_etags.clear()

    # -- retrieval -----------------------------------------------------------

    def search(self, query_vector: str, tsquery: str | None, top_k: int, candidates: int, rrf_k: int) -> list:
        self._record("search", query_vector, tsquery, top_k, candidates, rrf_k)
        return self.search_hits[:top_k]

    def documents_with_locations(self, document_ids: list[int]) -> dict[int, dict]:
        self._record("documents_with_locations", list(document_ids))
        return {i: self.doc_info[i] for i in document_ids if i in self.doc_info}
