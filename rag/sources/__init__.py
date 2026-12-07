"""The source systems: Paperless-ngx over REST, Nextcloud over WebDAV.

Both are read-only: nothing here ever writes back to Nextcloud or Paperless-ngx.
"""

from __future__ import annotations

from urllib.parse import quote

from ..config import Settings


def source_url(settings: Settings, source: str, source_id: str) -> str:
    """Where one item is in its source system, as a browser can open it.

    Answers and ingester log lines both use this, so a line in the log quotes
    the same address as the **Sources** list of an answer. The result is empty
    for an unknown source, and for a Nextcloud row stored before file ids were
    recorded: such a row holds a path, and there is no address to derive from it.
    """
    if source == "paperless":
        return f"{settings.paperless_public_url}/documents/{quote(source_id)}/details"
    if source == "nextcloud" and source_id.isdigit():
        return f"{settings.nextcloud_public_url}/index.php/f/{source_id}"
    return ""
