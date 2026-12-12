"""Turning downloaded bytes into text and a parsed document.

The documents here are built from scratch with the standard library only: using a
real parser would make the tests depend on the libraries extraction moved away
from. Each builder produces the smallest valid file of its type, which is enough
to show what the extractor keeps and how it reports what it cannot read.
"""

from __future__ import annotations

import io
import re
import zipfile
from types import SimpleNamespace

import pytest

from rag import extract
from rag.extract import ExtractError, extension, extract_text, parse_text


def text(path: str, data: bytes) -> str:
    """The normalised text of one downloaded file."""
    return extract_text(path, data).text


# ---- minimal documents -------------------------------------------------------


def build_docx(blocks, table=None) -> bytes:
    """A .docx whose ``blocks`` are (outline level or None, text) paragraphs.

    Word marks a heading either with a named style or with ``w:outlineLvl`` on the
    paragraph itself; the latter needs no styles.xml part.
    """
    paragraphs = []
    for outline, text in blocks:
        properties = f'<w:pPr><w:outlineLvl w:val="{outline}"/></w:pPr>' if outline is not None else ""
        paragraphs.append(f'<w:p>{properties}<w:r><w:t xml:space="preserve">{text}</w:t></w:r></w:p>')
    if table is not None:
        rows = "".join(
            "<w:tr>"
            + "".join(f"<w:tc><w:tcPr/><w:p><w:r><w:t>{cell}</w:t></w:r></w:p></w:tc>" for cell in row)
            + "</w:tr>"
            for row in table
        )
        paragraphs.append(f"<w:tbl><w:tblPr/>{rows}</w:tbl>")
    document = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f'<w:body>{"".join(paragraphs)}</w:body></w:document>'
    )
    return _zip(
        {
            "[Content_Types].xml": (
                '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                '<Default Extension="xml" ContentType="application/xml"/>'
                '<Override PartName="/word/document.xml" '
                'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
                "</Types>"
            ),
            "_rels/.rels": (
                '<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                '<Relationship Id="rId1" '
                'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
                'Target="word/document.xml"/></Relationships>'
            ),
            "word/document.xml": document,
        }
    )


def build_odt(blocks) -> bytes:
    """An .odt whose ``blocks`` are ("h"|"p", text)."""
    inner = "".join(
        f'<text:h text:outline-level="1">{text}</text:h>' if kind == "h" else f"<text:p>{text}</text:p>"
        for kind, text in blocks
    )
    content = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        "<office:document-content "
        'xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
        'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" office:version="1.2">'
        f"<office:body><office:text>{inner}</office:text></office:body></office:document-content>"
    )
    manifest = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<manifest:manifest xmlns:manifest="urn:oasis:names:tc:opendocument:xmlns:manifest:1.0" manifest:version="1.2">'
        '<manifest:file-entry manifest:full-path="/" manifest:media-type="application/vnd.oasis.opendocument.text"/>'
        '<manifest:file-entry manifest:full-path="content.xml" manifest:media-type="text/xml"/>'
        "</manifest:manifest>"
    )
    return _zip(
        {
            "mimetype": "application/vnd.oasis.opendocument.text",
            "META-INF/manifest.xml": manifest,
            "content.xml": content,
        },
        stored=("mimetype",),
    )


def build_pdf(text: bytes = b"Hello from a real PDF") -> bytes:
    """A one-page PDF drawing ``text``."""
    content = b"BT /F1 24 Tf 72 700 Td (%s) Tj ET" % text
    return (
        b"%PDF-1.4\n"
        b"1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
        b"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
        b"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents 4 0 R"
        b"/Resources<</Font<</F1 5 0 R>>>>>>endobj\n"
        b"4 0 obj<</Length " + str(len(content)).encode() + b">>stream\n" + content + b"\nendstream\nendobj\n"
        b"5 0 obj<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>endobj\n"
        b"trailer<</Root 1 0 R>>\n%%EOF\n"
    )


def _zip(entries: dict[str, str], stored: tuple[str, ...] = ()) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, body in entries.items():
            if name in stored:
                info = zipfile.ZipInfo(name)
                info.compress_type = zipfile.ZIP_STORED
                archive.writestr(info, body)
            else:
                archive.writestr(name, body)
    return buffer.getvalue()


class FakeConverter:
    """A DocumentConverter that hands back a canned result instead of parsing."""

    def __init__(self, status, messages=(), text=""):
        from docling.datamodel.base_models import InputFormat

        self.status, self.messages, self.text = status, messages, text
        self.seen: list[str] = []
        # The extractor asks the converter which types it accepts when wording an error.
        self.allowed_formats = [InputFormat(name) for name in extract.DOCLING_FORMAT_NAMES]

    def convert(self, source, **kwargs):
        self.seen.append(source.name)
        errors = [SimpleNamespace(error_message=message) for message in self.messages]
        document = SimpleNamespace(export_to_markdown=lambda **options: self.text)
        return SimpleNamespace(status=self.status, errors=errors, document=document)


@pytest.fixture
def fake_conversion(monkeypatch):
    """Replace the converter so a conversion reports whatever a test needs.

    Docling's own error wording changes between releases, so the tests that check
    how a complaint is translated feed it one directly rather than trying to
    provoke it from a file.
    """
    from docling.datamodel.base_models import ConversionStatus

    def install(messages=(), *, failed=True, text=""):
        converter = FakeConverter(
            ConversionStatus.FAILURE if failed else ConversionStatus.SUCCESS, messages, text
        )
        monkeypatch.setattr(extract, "_converter_instance", lambda: converter)
        return converter

    return install


# ---- choosing the reader -----------------------------------------------------


def test_extension_is_lowercased():
    assert extension("/Dokumenty/Rachunek.PDF") == ".pdf"
    assert extension("notes.Md") == ".md"
    assert extension("LICENSE") == ""


def test_plain_text_is_parsed_as_markdown(fake_conversion):
    converter = fake_conversion(failed=False, text="tresc")
    extract_text("notatka.txt", b"tresc")
    assert converter.seen == ["notatka.txt.md"]


def test_the_lines_of_a_plain_paragraph_are_joined():
    """The price of parsing everything as Markdown: soft line breaks disappear.

    An address written over four lines reads as one sentence to the chunker. It is
    still searchable, and it is the same trade-off a Word or PDF file already made.
    """
    assert text("adres.txt", "ul. Marszalkowska 1\n00-001 Warszawa\npok. 3\n".encode()) == (
        "ul. Marszalkowska 1 00-001 Warszawa pok. 3"
    )


def test_a_dash_at_the_start_of_a_note_stays_a_list_item():
    assert text("todo.md", "- kupic chleb\n- naprawic rower\n".encode()) == (
        "- kupic chleb\n- naprawic rower"
    )


# ---- plain text decoding -----------------------------------------------------


def test_plain_text_is_decoded_as_utf8():
    assert text("note.txt", "zażółć gęślą jaźń".encode("utf-8")) == "zażółć gęślą jaźń"


def test_a_utf8_byte_order_mark_is_removed():
    assert text("note.md", "\ufeffhello".encode("utf-8")) == "hello"


def test_utf16_with_bom_is_detected():
    assert text("note.txt", "hello".encode("utf-16")) == "hello"


def test_bytes_that_look_binary_are_refused():
    with pytest.raises(ExtractError, match="looks like a binary file"):
        text("image.txt", b"\x00\x01\x02\x03binary")


def test_text_in_another_encoding_still_produces_text():
    body = text("notatka.txt", "Złote myśli na wzgórzu".encode("cp1250"))
    assert "my" in body and "wzg" in body


# ---- PDF --------------------------------------------------------------------


def test_the_text_layer_of_a_pdf_is_read():
    assert text("list.pdf", build_pdf(b"Hello from a real PDF")) == "Hello from a real PDF"


def test_a_pdf_without_a_text_layer_is_reported_actionably():
    with pytest.raises(ExtractError, match="PDF has no text layer"):
        text("scan.pdf", build_pdf(b""))


def test_a_password_protected_pdf_is_reported(fake_conversion):
    """The library reads an unprotected file happily, so its complaint is fed in."""
    fake_conversion(["Failed to load document: the document is encrypted and requires a password"])
    with pytest.raises(ExtractError, match="password-protected PDF"):
        text("locked.pdf", b"%PDF-1.4\n")


def test_a_file_that_is_not_a_pdf_is_reported_as_damaged():
    with pytest.raises(ExtractError, match=r"damaged or unreadable \.pdf file"):
        text("file.pdf", b"this is not a PDF at all")


# ---- Word and OpenDocument ---------------------------------------------------


def test_docx_paragraphs_and_tables_are_extracted():
    data = build_docx([(None, "Sprzedaż"), (None, "Raz dwa trzy.")], [("Q1", "100"), ("Q2", "200")])
    body = text("raport.docx", data)
    assert "Sprzedaż" in body
    assert "Raz dwa trzy." in body
    assert "| Q1" in body and "100" in body
    assert "| Q2" in body and "200" in body


def test_a_docx_heading_becomes_markdown():
    """How many hashes a level-1 heading gets is docling's choice; that it is one is ours."""
    body = text("raport.docx", build_docx([(0, "Sprzedaż"), (None, "Raz dwa trzy.")]))
    assert body.startswith("# Sprzedaż") or body.startswith("## Sprzedaż")


def test_odt_paragraphs_and_headings_are_extracted():
    assert text("dokument.odt", build_odt([("h", "Nagłówek"), ("p", "Treść jedna.")])) == (
        "## Nagłówek\n\nTreść jedna."
    )


# ---- formats docling adds on top of the old extractors ----------------------


def test_html_keeps_its_structure_as_text():
    page = b"<html><body><h1>Plan</h1><p>Cze&#322;&#322;.</p></body></html>"
    assert text("strona.html", page) == "# Plan\n\nCzełł."


def test_a_spreadsheet_becomes_a_table():
    body = text("dane.csv", b"a,b\n1,2\n")
    assert "|" in body
    assert re.search(r"\|\s+1\s+\|", body)


def test_an_email_contributes_its_headers_and_body():
    message = (
        b"Subject: Spotkanie\r\nFrom: a@b.c\r\nDate: Mon, 1 Jan 2024 10:00:00 +0000\r\n"
        b"\r\nProsze o aktualizacje.\r\n"
    )
    body = text("mail.eml", message)
    assert "Spotkanie" in body
    assert "a@b.c" in body
    assert "Prosze o aktualizacje." in body


def test_latex_is_read_as_text():
    source = b"\\documentclass{article}\\begin{document}Wynik badania\\end{document}\n"
    assert text("praca.tex", source) == "Wynik badania"


# ---- what cannot be read -----------------------------------------------------


def test_a_type_this_stack_does_not_read_is_named():
    with pytest.raises(ExtractError, match=r"\.zip is not a type this stack reads"):
        text("archiwum.zip", b"PK\x03\x04" + b"junk" * 32)


@pytest.mark.parametrize(
    ("name", "data"),
    [
        ("raport.docx", b"PK\x03\x04" + b"junk" * 32),
        ("dokument.odt", b"PK\x03\x04" + b"junk" * 32),
        ("arkusz.xlsx", b"PK\x03\x04" + b"junk" * 32),
        ("wiadomosc.msg", bytes.fromhex("d0cf11e0a1b11ae1") + b"junk" * 32),
    ],
)
def test_a_damaged_file_of_a_known_type_says_so(name, data):
    ext = extension(name)
    with pytest.raises(ExtractError, match=re.escape(f"damaged or unreadable {ext} file")):
        text(name, data)


def test_a_complaint_about_a_missing_reader_is_translated(fake_conversion):
    """The wording docling's backends use when their library was left out of the image."""
    fake_conversion(["The 'python-oxmsg' package is required to process Outlook .msg files. "
                     "Install it with `pip install 'docling-slim[format-email]'`."])
    with pytest.raises(ExtractError, match="reader for this file type is not installed"):
        text("wiadomosc.msg", b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1")


def test_a_timeout_is_explained(fake_conversion):
    fake_conversion(["PDF parsing timeout exceeded: 120 seconds"])
    with pytest.raises(ExtractError, match=r"took longer than \d+ seconds"):
        text("wolny.pdf", b"%PDF-1.4\n")


def test_an_unrecognised_complaint_falls_back_to_the_extension(fake_conversion):
    fake_conversion(["MsWordDocumentBackend could not load document 4f2a9c1b7d0e3a55"])
    with pytest.raises(ExtractError, match=re.escape("damaged or unreadable .docx file")):
        text("czegos.docx", b"whatever")


def test_an_empty_document_of_any_type_is_skipped(fake_conversion):
    fake_conversion([], failed=False, text="   \n")
    with pytest.raises(ExtractError, match="no text found in the file"):
        text("pusty.docx", b"whatever")


def test_an_absurd_extraction_is_refused(fake_conversion, monkeypatch):
    monkeypatch.setattr(extract, "MAX_EXTRACT_CHARS", 100)
    fake_conversion([], failed=False, text="x" * 101)
    with pytest.raises(ExtractError, match="more than the 100 limit"):
        text("dlugi.docx", b"whatever")


def test_an_unexpected_failure_becomes_one_extract_error(monkeypatch):
    def boom():
        raise RuntimeError("backend exploded")

    monkeypatch.setattr(extract, "_converter_instance", boom)
    with pytest.raises(ExtractError, match=r"cannot read \.pdf: RuntimeError: backend exploded"):
        text("file.pdf", b"%PDF-1.4\n")


# ---- text that never was a file ----------------------------------------------


def test_paperless_text_is_parsed_like_a_file():
    assert parse_text("Faktura VAT", "Faktura VAT\n\nDo zaplaty 100 zl").text == (
        "Faktura VAT\n\nDo zaplaty 100 zl"
    )


def test_paperless_text_comes_back_with_a_document_to_chunk():
    document = parse_text("Instrukcja", "# Uruchomienie\n\nNacisnij przycisk.").document
    assert [item.text for item in document.texts] == ["Uruchomienie", "Nacisnij przycisk."]


def test_paperless_document_without_ocr_text_is_empty_not_an_error():
    """Paperless-ngx answers such a document with an empty string; the sync records it as skipped."""
    extracted = parse_text("Skan", "")
    assert extracted.text == ""
    assert extracted.document.texts == []
