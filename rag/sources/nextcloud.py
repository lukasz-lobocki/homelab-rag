"""Nextcloud source: lists and downloads files over WebDAV."""

from __future__ import annotations

import fnmatch
import logging
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime
from email.utils import parsedate_to_datetime
from typing import Iterator
from urllib.parse import quote, unquote, urlparse

import requests

from ..config import Settings

log = logging.getLogger("rag.nextcloud")

_DAV = "{DAV:}"
_OC = "{http://owncloud.org/ns}"
_MARKER = "/remote.php/dav/files/"

_PROPFIND = """<?xml version="1.0" encoding="utf-8"?>
<d:propfind xmlns:d="DAV:" xmlns:oc="http://owncloud.org/ns">
  <d:prop>
    <d:resourcetype/><d:getetag/><d:getlastmodified/><d:getcontentlength/><d:getcontenttype/><oc:fileid/>
  </d:prop>
</d:propfind>"""


class TooLarge(Exception):
    pass


@dataclass
class Entry:
    path: str  # '/Documents/note.md'; folders end with '/'
    is_dir: bool
    etag: str
    fileid: str
    size: int
    modified: datetime | None
    content_type: str


@dataclass
class WalkState:
    """What a walk learned about folders, for the next run's change detection."""

    visited: dict[str, str] = field(default_factory=dict)  # folder path -> etag
    pruned: list[str] = field(default_factory=list)  # unchanged folders that were not opened


class NextcloudClient:
    def __init__(self, settings: Settings):
        self.s = settings
        self.dav = f"{settings.nextcloud_url}{_MARKER}{quote(settings.nextcloud_user, safe='')}"
        self.http = requests.Session()
        self.http.auth = (settings.nextcloud_user, settings.nextcloud_app_password)

    def close(self) -> None:
        self.http.close()

    def _url(self, path: str) -> str:
        return self.dav + quote(path, safe="/")

    @staticmethod
    def _path_from_href(href: str) -> str:
        path = unquote(urlparse(href).path)
        start = path.find(_MARKER)
        if start < 0:
            raise ValueError(f"unexpected WebDAV href {href!r}")
        _user, _, tail = path[start + len(_MARKER) :].partition("/")
        return "/" + tail

    def propfind(self, folder: str) -> list[Entry]:
        response = self.http.request(
            "PROPFIND",
            self._url(folder),
            data=_PROPFIND.encode("utf-8"),
            headers={"Depth": "1", "Content-Type": "application/xml; charset=utf-8"},
            timeout=(10, 120),
        )
        if response.status_code == 401:
            raise RuntimeError("Nextcloud rejected the credentials (check NEXTCLOUD_USER and NEXTCLOUD_APP_PASSWORD)")
        if response.status_code == 404:
            raise RuntimeError(f"Nextcloud folder {folder!r} does not exist for user {self.s.nextcloud_user!r}")
        if response.status_code != 207:
            raise RuntimeError(f"PROPFIND {folder!r} returned HTTP {response.status_code}: {response.text[:200]}")
        entries = []
        for node in ET.fromstring(response.content).iter(f"{_DAV}response"):
            href = node.findtext(f"{_DAV}href") or ""
            props = None
            for propstat in node.iter(f"{_DAV}propstat"):
                if " 200 " in (propstat.findtext(f"{_DAV}status") or ""):
                    props = propstat.find(f"{_DAV}prop")
            if props is None:
                continue
            path = self._path_from_href(href)
            is_dir = props.find(f"{_DAV}resourcetype/{_DAV}collection") is not None
            if is_dir and not path.endswith("/"):
                path += "/"
            modified = None
            raw_modified = props.findtext(f"{_DAV}getlastmodified")
            if raw_modified:
                try:
                    modified = parsedate_to_datetime(raw_modified)
                except (TypeError, ValueError):
                    modified = None
            try:
                size = int(props.findtext(f"{_DAV}getcontentlength") or 0)
            except ValueError:
                size = 0
            entries.append(
                Entry(
                    path=path,
                    is_dir=is_dir,
                    etag=(props.findtext(f"{_DAV}getetag") or "").strip('"'),
                    fileid=(props.findtext(f"{_OC}fileid") or "").strip(),
                    size=size,
                    modified=modified,
                    content_type=props.findtext(f"{_DAV}getcontenttype") or "",
                )
            )
        return entries

    def is_excluded(self, path: str) -> bool:
        if any(part.startswith(".") for part in path.split("/") if part):
            return True  # hidden files and folders (.git, .obsidian, .trash, ...)
        return any(fnmatch.fnmatchcase(path, pattern) for pattern in self.s.nextcloud_exclude)

    def walk(self, known_etags: dict[str, str], state: WalkState) -> Iterator[Entry]:
        """Yield every file below the configured folders.

        Nextcloud changes a folder's etag whenever anything below it changes, so
        a subfolder whose etag matches the one saved by the last complete run is
        not opened at all. Pass an empty `known_etags` to force a full walk.
        """
        stack = list(reversed(self.s.nextcloud_paths))
        while stack:
            folder = stack.pop()
            subfolders = []
            for entry in self.propfind(folder):
                if entry.path == folder:
                    state.visited[folder] = entry.etag
                    continue
                if self.is_excluded(entry.path):
                    continue
                if not entry.is_dir:
                    yield entry
                elif entry.etag and known_etags.get(entry.path) == entry.etag:
                    state.pruned.append(entry.path)
                else:
                    subfolders.append(entry.path)
            stack.extend(reversed(subfolders))

    def download(self, path: str, max_bytes: int) -> bytes:
        with self.http.get(self._url(path), stream=True, timeout=(10, 300)) as response:
            if response.status_code != 200:
                raise RuntimeError(f"GET {path!r} returned HTTP {response.status_code}")
            data = bytearray()
            for block in response.iter_content(1 << 16):
                data += block
                if len(data) > max_bytes:
                    raise TooLarge(path)
            return bytes(data)
