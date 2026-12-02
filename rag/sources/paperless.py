"""Paperless-ngx source: reads documents through the REST API.

Paperless-ngx has already extracted (and, for scans, OCRed) the text of every
document, so the `content` field is used as is and no file is downloaded.
"""

from __future__ import annotations

import logging
from typing import Iterator

import requests

from ..config import Settings

log = logging.getLogger("rag.paperless")


class PaperlessClient:
    def __init__(self, settings: Settings):
        self.s = settings
        self.base = settings.paperless_url
        self.http = requests.Session()
        accept = "application/json"
        if settings.paperless_api_version:
            accept += f"; version={settings.paperless_api_version}"
        self.http.headers.update({"Authorization": f"Token {settings.paperless_token}", "Accept": accept})
        self._names: dict[str, dict[int, str]] = {}

    def close(self) -> None:
        self.http.close()

    def _get(self, path: str, params: dict | None = None) -> dict:
        response = self.http.get(self.base + path, params=params, timeout=(10, 120))
        if response.status_code in (401, 403):
            raise RuntimeError("Paperless-ngx rejected the token (check PAPERLESS_TOKEN)")
        if response.status_code == 406:
            raise RuntimeError("Paperless-ngx does not support PAPERLESS_API_VERSION; leave it empty")
        if response.status_code != 200:
            raise RuntimeError(f"GET {path} returned HTTP {response.status_code}: {response.text[:200]}")
        return response.json()

    def _pages(self, path: str, params: dict) -> Iterator[dict]:
        # Page by number instead of following `next`: that link carries the
        # hostname Paperless-ngx believes it has, which a container may not reach.
        page = 1
        while True:
            data = self._get(path, {**params, "page": page})
            yield from data.get("results", [])
            if not data.get("next"):
                return
            page += 1

    def list_versions(self) -> Iterator[tuple[str, str]]:
        """(document id, modified timestamp) for every document the token can see."""
        params = {"page_size": 250, "ordering": "id", "fields": "id,modified"}
        for row in self._pages("/api/documents/", params):
            yield str(row["id"]), str(row.get("modified") or "")

    def get_document(self, document_id: str) -> dict:
        return self._get(f"/api/documents/{document_id}/")

    def get_checksums(self, document_id: str) -> list[str]:
        """Checksums of the original and the archived file, as stored by Paperless-ngx."""
        meta = self._get(f"/api/documents/{document_id}/metadata/")
        values = [meta.get("original_checksum"), meta.get("archive_checksum")]
        return sorted({str(v).lower() for v in values if v})

    def names(self, kind: str) -> dict[int, str]:
        """id -> name for 'tags', 'correspondents' or 'document_types'."""
        if kind not in self._names:
            try:
                self._names[kind] = {
                    row["id"]: row.get("name", "") for row in self._pages(f"/api/{kind}/", {"page_size": 250})
                }
            except RuntimeError as exc:  # names are nice to have, not essential
                log.warning("could not read %s: %s", kind, exc)
                self._names[kind] = {}
        return self._names[kind]
