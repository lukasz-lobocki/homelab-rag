"""The two source clients: request shapes, error wording and paging.

Both talk to a real server through a ``requests.Session``; here that session is
:class:`tests.doubles.FakeHTTP`, so these tests pin down what the clients send
and how they translate a surprising answer - without a Nextcloud or a
Paperless-ngx anywhere.
"""

from __future__ import annotations

import pytest

from rag.sources.nextcloud import NextcloudClient, TooLarge, WalkState
from rag.sources.paperless import PaperlessClient
from tests.doubles import FakeHTTP, FakeResponse

# ---- helpers ----------------------------------------------------------------


def with_fake_http(client, *responses):
    """Swap the session but keep the headers/auth the client configured itself."""
    fake = FakeHTTP(*responses)
    fake.headers.update(client.http.headers)
    fake.auth = client.http.auth
    client.http = fake
    return client


def paperless(settings, *responses) -> PaperlessClient:
    return with_fake_http(PaperlessClient(settings), *responses)


def nextcloud(settings, *responses) -> NextcloudClient:
    return with_fake_http(NextcloudClient(settings), *responses)


def page(results, next_link=None):
    return FakeResponse(200, json_data={"results": results, "next": next_link})


PROPFIND_BODY = """<?xml version="1.0"?>
<d:multistatus xmlns:d="DAV:" xmlns:oc="http://owncloud.org/ns">
  <d:response>
    <d:href>/remote.php/dav/files/ada/Docs/</d:href>
    <d:propstat>
      <d:status>HTTP/1.1 200 OK</d:status>
      <d:prop>
        <d:resourcetype><d:collection/></d:resourcetype>
        <d:getetag>"folder-etag"</d:getetag>
        <d:getlastmodified>Sat, 02 Mar 2024 10:00:00 GMT</d:getlastmodified>
        <oc:fileid>00000001</oc:fileid>
      </d:prop>
    </d:propstat>
  </d:response>
  <d:response>
    <d:href>/remote.php/dav/files/ada/Docs/faktura.pdf</d:href>
    <d:propstat>
      <d:status>HTTP/1.1 200 OK</d:status>
      <d:prop>
        <d:resourcetype/>
        <d:getetag>"abc123"</d:getetag>
        <d:getcontentlength>1234</d:getcontentlength>
        <d:getcontenttype>application/pdf</d:getcontenttype>
        <d:getlastmodified>Fri, 01 Mar 2024 09:00:00 GMT</d:getlastmodified>
        <oc:fileid>00000042</oc:fileid>
      </d:prop>
    </d:propstat>
  </d:response>
  <d:response>
    <d:href>/remote.php/dav/files/ada/Docs/bez-etag.txt</d:href>
    <d:propstat>
      <d:status>HTTP/1.1 424 Failed Dependency</d:status>
    </d:propstat>
  </d:response>
</d:multistatus>"""


# ---- Paperless-ngx ----------------------------------------------------------


def test_paperless_authenticates_with_a_token_and_declares_the_api_version(make_settings):
    settings = make_settings(PAPERLESS_URL="http://plx:8000", PAPERLESS_TOKEN="secret", PAPERLESS_API_VERSION="6")
    client = paperless(settings)
    assert client.http.headers["Authorization"] == "Token secret"
    assert client.http.headers["Accept"] == "application/json; version=6"


def test_paperless_accepts_any_api_version_when_none_is_configured(settings):
    client = paperless(settings)
    assert client.http.headers["Accept"] == "application/json"


def test_paperless_lists_documents_page_by_page(settings):
    client = paperless(
        settings,
        page([{"id": 1, "modified": "2024-01-01T00:00:00Z"}, {"id": 2, "modified": None}], next_link="/api/documents/?page=2"),
        page([{"id": 3, "modified": "2024-02-02T00:00:00Z"}]),
    )
    assert list(client.list_versions()) == [("1", "2024-01-01T00:00:00Z"), ("2", ""), ("3", "2024-02-02T00:00:00Z")]
    first = client.http.calls[0]
    assert first.url == settings.paperless_url + "/api/documents/"
    assert first.params["page"] == 1
    assert first.params["fields"] == "id,modified"
    assert client.http.calls[1].params["page"] == 2


def test_paperless_pages_by_number_not_by_the_next_link(settings):
    # The `next` URL carries the hostname Paperless-ngx thinks it has, which a
    # container often cannot reach; only its truthiness may be used.
    client = paperless(settings, page([{"id": 1}], next_link="http://internal-host/api/documents/?page=2"), page([]))
    assert list(client.list_versions()) == [("1", "")]
    assert client.http.calls[1].url == settings.paperless_url + "/api/documents/"


def test_paperless_reports_a_rejected_token_actionably(settings):
    client = paperless(settings, FakeResponse(401, text="Unauthorized"))
    with pytest.raises(RuntimeError, match=r"Paperless-ngx rejected the token \(check PAPERLESS_TOKEN\)"):
        client.get_document("1")


def test_paperless_blames_the_api_version_setting_on_a_406(settings):
    client = paperless(settings, FakeResponse(406))
    with pytest.raises(RuntimeError, match="does not support PAPERLESS_API_VERSION"):
        client.get_document("1")


def test_paperless_includes_the_status_and_body_of_any_other_error(settings):
    client = paperless(settings, FakeResponse(500, text="Internal Server Error"))
    with pytest.raises(RuntimeError, match=r"GET /api/documents/1/ returned HTTP 500: Internal Server Error"):
        client.get_document("1")


def test_paperless_checksums_are_lowercased_deduplicated_and_sorted(settings):
    client = paperless(
        settings,
        FakeResponse(200, json_data={"original_checksum": "BBB", "archive_checksum": "aaa"}),
        FakeResponse(200, json_data={"original_checksum": "X", "archive_checksum": "x"}),
        FakeResponse(200, json_data={"original_checksum": None, "archive_checksum": "y"}),
    )
    assert client.get_checksums("1") == ["aaa", "bbb"]
    assert client.get_checksums("2") == ["x"], "the same checksum twice is one value"
    assert client.get_checksums("3") == ["y"], "a missing archived file is ignored"


def test_paperless_names_are_fetched_once_and_cached(settings):
    client = paperless(settings, page([{"id": 5, "name": "Przychody"}, {"id": 6, "name": "Wydatki"}]))
    assert client.names("tags") == {5: "Przychody", 6: "Wydatki"}
    assert client.names("tags") == {5: "Przychody", 6: "Wydatki"}
    assert len(client.http.calls) == 1, "the tag list is read once per sync"


def test_paperless_names_degrade_to_empty_rather_than_failing_a_sync(settings):
    client = paperless(settings, FakeResponse(403, text="nope"))
    assert client.names("correspondents") == {}
    assert len(client.http.calls) == 1, "the failed lookup is remembered too"


def test_paperless_close_closes_the_session(settings):
    client = paperless(settings)
    client.close()
    assert client.http.closed is True


# ---- Nextcloud: paths and filters -------------------------------------------


def test_nextcloud_builds_the_dav_root_from_the_settings(make_settings):
    settings = make_settings(NEXTCLOUD_URL="https://cloud.example.com", NEXTCLOUD_USER="ada l")
    client = NextcloudClient(settings)
    assert client.dav == "https://cloud.example.com/remote.php/dav/files/ada%20l"
    assert client._url("/Docs/faktura pdf.pdf") == (
        "https://cloud.example.com/remote.php/dav/files/ada%20l/Docs/faktura%20pdf.pdf"
    )


def test_nextcloud_sends_the_app_password_as_basic_auth(make_settings):
    settings = make_settings(NEXTCLOUD_USER="ada", NEXTCLOUD_APP_PASSWORD="pw")
    client = NextcloudClient(settings)
    assert client.http.auth == ("ada", "pw")


@pytest.mark.parametrize(
    "href,expected",
    [
        ("/remote.php/dav/files/ada/Docs/faktura.pdf", "/Docs/faktura.pdf"),
        ("https://cloud.example.com/remote.php/dav/files/ada/", "/"),
        ("/remote.php/dav/files/ada/Docs/Sp%C3%B3%C5%82ka%20PDF.pdf", "/Docs/Spółka PDF.pdf"),
        ("/remote.php/dav/files/ada/", "/"),
    ],
)
def test_nextcloud_turns_a_webdav_href_into_a_plain_path(settings, href, expected):
    assert NextcloudClient._path_from_href(href) == expected


def test_nextcloud_rejects_an_href_from_another_endpoint(settings):
    with pytest.raises(ValueError, match="unexpected WebDAV href"):
        NextcloudClient._path_from_href("/remote.php/dav/uploads/ada/part1")


def test_hidden_files_and_folders_are_always_excluded(make_settings):
    client = nextcloud(make_settings(NEXTCLOUD_EXCLUDE=""))
    assert client.is_excluded("/Docs/.hidden.txt")
    assert client.is_excluded("/.obsidian/workspace.json")
    assert client.is_excluded("/Docs/.git/config")
    assert not client.is_excluded("/Docs/notes.md")


def test_exclude_patterns_match_the_whole_path(make_settings):
    client = nextcloud(make_settings(NEXTCLOUD_EXCLUDE="*/tmp/*,*.bak"))
    assert client.is_excluded("/Docs/tmp/x.pdf")
    assert client.is_excluded("/old.bak")
    assert not client.is_excluded("/Docs/x.pdf")


def test_exclude_patterns_are_case_sensitive(make_settings):
    client = nextcloud(make_settings(NEXTCLOUD_EXCLUDE="*.TMP"))
    assert client.is_excluded("/Docs/a.TMP")
    assert not client.is_excluded("/Docs/a.tmp")


# ---- Nextcloud: PROPFIND ----------------------------------------------------


def propfind_client(settings, body=PROPFIND_BODY, status=207):
    return nextcloud(settings, FakeResponse(status, text=body, content=body.encode("utf-8")))


def test_propfind_reads_files_folders_etags_and_ids(settings):
    entries = propfind_client(settings).propfind("/Docs/")
    folder, note = entries
    assert (folder.path, folder.is_dir, folder.etag) == ("/Docs/", True, "folder-etag"), "quotes are stripped"
    assert (note.path, note.is_dir, note.etag, note.fileid) == ("/Docs/faktura.pdf", False, "abc123", "00000042")
    assert (note.size, note.content_type) == (1234, "application/pdf")
    assert note.modified.strftime("%Y-%m-%d %H:%M") == "2024-03-01 09:00"


def test_propfind_only_asks_for_one_level(settings):
    client = propfind_client(settings)
    client.propfind("/Docs/")
    call = client.http.calls[0]
    assert call.method == "PROPFIND"
    assert call.headers["Depth"] == "1"
    assert b"<oc:fileid/>" in call.data


def test_propfind_skips_entries_without_a_successful_propstat(settings):
    entries = propfind_client(settings).propfind("/Docs/")
    assert [e.path for e in entries] == ["/Docs/", "/Docs/faktura.pdf"], "the 424 entry is not an entry"


def test_propfind_tolerates_missing_or_broken_values(settings):
    body = """<?xml version="1.0"?>
<d:multistatus xmlns:d="DAV:" xmlns:oc="http://owncloud.org/ns">
  <d:response>
    <d:href>/remote.php/dav/files/ada/x.bin</d:href>
    <d:propstat>
      <d:status>HTTP/1.1 200 OK</d:status>
      <d:prop>
        <d:resourcetype/>
        <d:getcontentlength>not-a-number</d:getcontentlength>
        <d:getlastmodified>whenever</d:getlastmodified>
      </d:prop>
    </d:propstat>
  </d:response>
</d:multistatus>"""
    (entry,) = nextcloud(settings, FakeResponse(207, content=body.encode())).propfind("/")
    assert (entry.etag, entry.fileid, entry.size, entry.modified, entry.content_type) == ("", "", 0, None, "")


def test_propfind_reports_bad_credentials(settings):
    client = propfind_client(settings, body="", status=401)
    with pytest.raises(RuntimeError, match=r"Nextcloud rejected the credentials \(check NEXTCLOUD_USER and NEXTCLOUD_APP_PASSWORD\)"):
        client.propfind("/Docs/")


def test_propfind_reports_a_missing_folder(settings):
    client = propfind_client(settings, body="", status=404)
    with pytest.raises(RuntimeError, match="folder '/Docs/' does not exist for user"):
        client.propfind("/Docs/")


def test_propfind_reports_anything_else_with_its_status(settings):
    client = propfind_client(settings, body="boom", status=500)
    with pytest.raises(RuntimeError, match=r"PROPFIND '/Docs/' returned HTTP 500: boom"):
        client.propfind("/Docs/")


# ---- Nextcloud: walking -----------------------------------------------------


def multistatus(*blocks: str) -> bytes:
    return (
        '<?xml version="1.0"?><d:multistatus xmlns:d="DAV:" xmlns:oc="http://owncloud.org/ns">'
        + "".join(blocks)
        + "</d:multistatus>"
    ).encode("utf-8")


def d_file(path: str, etag: str = "e") -> str:
    return (
        f"<d:response><d:href>/remote.php/dav/files/ada{path}</d:href><d:propstat>"
        f"<d:status>HTTP/1.1 200 OK</d:status><d:prop><d:resourcetype/><d:getetag>&quot;{etag}&quot;</d:getetag>"
        f"<oc:fileid>id{path}</oc:fileid></d:prop></d:propstat></d:response>"
    )


def d_folder(path: str, etag: str = "e") -> str:
    return (
        f"<d:response><d:href>/remote.php/dav/files/ada{path}/</d:href><d:propstat>"
        f"<d:status>HTTP/1.1 200 OK</d:status><d:prop><d:resourcetype><d:collection/></d:resourcetype>"
        f"<d:getetag>&quot;{etag}&quot;</d:getetag><oc:fileid>id{path}</oc:fileid></d:prop></d:propstat></d:response>"
    )


def walk(settings, client, known=None):
    state = WalkState()
    entries = list(client.walk(known or {}, state))
    return entries, state


def test_walk_descends_into_every_subfolder(make_settings):
    settings = make_settings(NEXTCLOUD_PATHS="/Docs")
    client = nextcloud(
        settings,
        FakeResponse(207, content=multistatus(d_folder("/Docs"), d_file("/Docs/a.md"), d_folder("/Docs/deep"))),
        FakeResponse(207, content=multistatus(d_folder("/Docs/deep"), d_file("/Docs/deep/b.md"))),
    )
    entries, state = walk(settings, client)
    assert [e.path for e in entries] == ["/Docs/a.md", "/Docs/deep/b.md"]
    assert state.pruned == []
    assert len(client.http.calls) == 2, "the subfolder was opened"


def test_walk_remembers_the_etag_of_every_folder_it_opened(make_settings):
    settings = make_settings(NEXTCLOUD_PATHS="/Docs")
    client = nextcloud(
        settings,
        FakeResponse(207, content=multistatus(d_folder("/Docs", "top"), d_folder("/Docs/deep", "deep"))),
        FakeResponse(207, content=multistatus(d_folder("/Docs/deep", "deep"))),
    )
    _entries, state = walk(settings, client)
    assert state.visited == {"/Docs/": "top", "/Docs/deep/": "deep"}


def test_walk_does_not_open_a_folder_whose_etag_did_not_change(make_settings):
    settings = make_settings(NEXTCLOUD_PATHS="/Docs")
    client = nextcloud(settings, FakeResponse(207, content=multistatus(d_folder("/Docs", "top"), d_folder("/Docs/deep", "same"))))
    entries, state = walk(settings, client, known={"/Docs/deep/": "same"})
    assert entries == []
    assert state.pruned == ["/Docs/deep/"], "the caller uses this to spare its files from the delete sweep"
    assert len(client.http.calls) == 1, "the unchanged folder was never listed"


def test_walk_opens_a_folder_again_when_its_etag_changed(make_settings):
    settings = make_settings(NEXTCLOUD_PATHS="/Docs")
    client = nextcloud(
        settings,
        FakeResponse(207, content=multistatus(d_folder("/Docs", "top"), d_folder("/Docs/deep", "new"))),
        FakeResponse(207, content=multistatus(d_folder("/Docs/deep", "new"), d_file("/Docs/deep/b.md"))),
    )
    entries, state = walk(settings, client, known={"/Docs/deep/": "old"})
    assert [e.path for e in entries] == ["/Docs/deep/b.md"]
    assert state.pruned == []


def test_walk_never_prunes_a_folder_without_an_etag(make_settings):
    settings = make_settings(NEXTCLOUD_PATHS="/Docs")
    body = multistatus(
        d_folder("/Docs", "top"),
        '<d:response><d:href>/remote.php/dav/files/ada/ghost/</d:href><d:propstat>'
        "<d:status>HTTP/1.1 200 OK</d:status><d:prop><d:resourcetype><d:collection/></d:resourcetype>"
        "<oc:fileid>g</oc:fileid></d:prop></d:propstat></d:response>",
    )
    client = nextcloud(
        settings,
        FakeResponse(207, content=body),
        FakeResponse(207, content=multistatus(d_folder("/ghost", ""), d_file("/ghost/x.md"))),
    )
    entries, _state = walk(settings, client, known={"/ghost/": ""})
    assert [e.path for e in entries] == ["/ghost/x.md"]


def test_walk_skips_hidden_and_excluded_entries(make_settings):
    settings = make_settings(NEXTCLOUD_PATHS="/Docs", NEXTCLOUD_EXCLUDE="*/skip/*")
    client = nextcloud(
        settings,
        FakeResponse(
            207,
            content=multistatus(
                d_folder("/Docs"),
                d_file("/Docs/.hidden.md"),
                d_folder("/Docs/.trash"),
                d_folder("/Docs/skip"),
                d_file("/Docs/keep.md"),
            ),
        ),
    )
    entries, state = walk(settings, client)
    assert [e.path for e in entries] == ["/Docs/keep.md"]
    assert state.pruned == [], "excluded folders are not recorded as pruned"


def test_walk_walks_every_configured_folder(make_settings):
    settings = make_settings(NEXTCLOUD_PATHS="/A,/B")
    client = nextcloud(
        settings,
        FakeResponse(207, content=multistatus(d_folder("/A"), d_file("/A/a.md"))),
        FakeResponse(207, content=multistatus(d_folder("/B"), d_file("/B/b.md"))),
    )
    entries, _state = walk(settings, client)
    assert sorted(e.path for e in entries) == ["/A/a.md", "/B/b.md"]


# ---- Nextcloud: download ----------------------------------------------------


def test_download_concatenates_the_streamed_blocks(settings):
    client = nextcloud(settings, FakeResponse(200, blocks=[b"Ala ", b"ma ", b"kota"]))
    assert client.download("/Docs/a.txt", 1024) == b"Ala ma kota"
    assert client.http.calls[0].kwargs["stream"] is True


def test_download_stops_as_soon_as_the_file_is_too_big(settings):
    client = nextcloud(settings, FakeResponse(200, blocks=[b"12345", b"67890"]))
    with pytest.raises(TooLarge):
        client.download("/Docs/big.pdf", 7)


def test_download_reports_a_non_200(settings):
    client = nextcloud(settings, FakeResponse(404))
    with pytest.raises(RuntimeError, match=r"GET '/Docs/a.txt' returned HTTP 404"):
        client.download("/Docs/a.txt", 1024)


def test_download_closes_the_response_even_when_the_size_check_fails(settings):
    response = FakeResponse(200, blocks=[b"12345", b"67890"])
    client = nextcloud(settings, response)
    with pytest.raises(TooLarge):
        client.download("/Docs/big.pdf", 7)
    assert response.closed is True
