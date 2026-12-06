"""Turning downloaded bytes into plain text."""

from __future__ import annotations

import io
import subprocess
import sys
from importlib import util as module_util

import pytest

from rag.extract import ExtractError, extension, extract_text


def test_extension_is_lowercased():
    assert extension("/Dokumenty/Rachunek.PDF") == ".pdf"
    assert extension("notes.Md") == ".md"
    assert extension("LICENSE") == ""


def test_plain_text_is_decoded_as_utf8():
    assert extract_text("note.txt", "zażółć gęślą jaźń".encode("utf-8")) == "zażółć gęślą jaźń"


def test_a_utf8_byte_order_mark_is_removed():
    assert extract_text("note.md", "\ufeffhello".encode("utf-8")) == "hello"


def test_utf16_with_bom_is_detected():
    assert extract_text("note.txt", "hello".encode("utf-16")) == "hello"


def test_bytes_that_look_binary_are_refused():
    with pytest.raises(ExtractError, match="looks like a binary file"):
        extract_text("image.txt", b"\x00\x01\x02\x03binary")


def test_text_in_another_encoding_still_produces_text():
    data = "Złote myśli na wzgórzu".encode("cp1250")
    text = extract_text("notatka.txt", data)
    assert "my" in text and "wzg" in text


def test_an_unknown_failure_becomes_one_extract_error():
    with pytest.raises(ExtractError, match=r"cannot read \.pdf:"):
        extract_text("file.pdf", b"this is not a PDF at all")


# ---- PDF --------------------------------------------------------------------


def _pdf_bytes(writer) -> bytes:
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def test_a_pdf_without_a_text_layer_is_reported_actionably():
    from pypdf import PdfWriter

    writer = PdfWriter()
    writer.add_blank_page(200, 200)
    with pytest.raises(ExtractError, match="PDF has no text layer"):
        extract_text("scan.pdf", _pdf_bytes(writer))


def test_a_password_protected_pdf_is_reported():
    from pypdf import PdfWriter

    writer = PdfWriter()
    writer.add_blank_page(200, 200)
    writer.encrypt("secret", algorithm="RC4-128")
    with pytest.raises(ExtractError, match="password-protected PDF"):
        extract_text("locked.pdf", _pdf_bytes(writer))


# ---- docx -------------------------------------------------------------------


def test_docx_headings_become_markdown_and_tables_become_rows():
    import docx

    document = docx.Document()
    document.add_heading("Sprzedaż", level=1)
    document.add_paragraph("Raz dwa trzy.")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Q1"
    table.cell(0, 1).text = "100"
    table.cell(1, 0).text = "Q2"
    table.cell(1, 1).text = "200"
    buffer = io.BytesIO()
    document.save(buffer)

    text = extract_text("raport.docx", buffer.getvalue())
    assert "# Sprzedaż" in text
    assert "Raz dwa trzy." in text
    assert "Q1 | 100" in text
    assert "Q2 | 200" in text


def test_docx_merged_cells_are_not_repeated():
    import docx

    document = docx.Document()
    table = document.add_table(rows=1, cols=3)
    table.cell(0, 0).text = "Razem"
    table.cell(0, 1).merge(table.cell(0, 2))
    buffer = io.BytesIO()
    document.save(buffer)

    text = extract_text("tabela.docx", buffer.getvalue())
    assert text.strip() == "Razem |"
    assert "| |" not in text, "the merged cell must not repeat"


# ---- odt --------------------------------------------------------------------


def test_odt_paragraphs_and_headings_are_extracted():
    from odf.opendocument import OpenDocumentText
    from odf.text import H, P

    document = OpenDocumentText()
    document.text.addElement(H(outlinelevel=1, text="Nagłówek"))
    document.text.addElement(P(text="Treść jedna."))
    buffer = io.BytesIO()
    document.write(buffer)

    assert extract_text("dokument.odt", buffer.getvalue()) == "# Nagłówek\n\nTreść jedna."


# ---- Outlook .msg -----------------------------------------------------------


def test_a_file_that_is_not_outlook_is_refused():
    with pytest.raises(ExtractError, match="not an Outlook .msg file"):
        extract_text("mail.msg", b"plain bytes without the OLE2 signature")


def test_a_missing_extract_msg_says_how_to_install_it(monkeypatch):
    monkeypatch.setattr(module_util, "find_spec", lambda name: None)
    ole2 = bytes.fromhex("d0cf11e0a1b11ae1") + b"\0" * 64
    with pytest.raises(ExtractError, match=r"extract_msg package is not installed \(pip install extract-msg\)"):
        extract_text("mail.msg", ole2)


def test_the_body_of_a_message_is_read_through_extract_msg(monkeypatch):
    calls = []

    def fake_run(argv, **kwargs):
        calls.append((argv, kwargs))
        return subprocess.CompletedProcess(argv, 0, stdout="Cześć,\ntu treść maila.\n".encode(), stderr=b"")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(module_util, "find_spec", lambda name: object())
    ole2 = bytes.fromhex("d0cf11e0a1b11ae1") + b"\0" * 64

    assert extract_text("mail.msg", ole2) == "Cześć,\ntu treść maila.\n"

    argv, kwargs = calls[0]
    assert argv[:4] == [sys.executable, "-m", "extract_msg", "--dump-stdout"]
    assert argv[4].endswith("message.msg"), "the download must keep a neutral file name"
    assert kwargs["timeout"] > 0 and kwargs["check"] is False


def test_a_message_without_a_body_is_skipped(monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda argv, **kwargs: subprocess.CompletedProcess(argv, 0, b"None\n", b""))
    monkeypatch.setattr(module_util, "find_spec", lambda name: object())
    ole2 = bytes.fromhex("d0cf11e0a1b11ae1") + b"\0" * 64
    with pytest.raises(ExtractError, match="no text body"):
        extract_text("mail.msg", ole2)


def test_a_failing_extract_msg_reports_its_last_stderr_line(monkeypatch):
    error = b"first complaint\nOleFileError: broken directory\n"
    monkeypatch.setattr(subprocess, "run", lambda argv, **kwargs: subprocess.CompletedProcess(argv, 1, b"", error))
    monkeypatch.setattr(module_util, "find_spec", lambda name: object())
    ole2 = bytes.fromhex("d0cf11e0a1b11ae1") + b"\0" * 64
    with pytest.raises(ExtractError, match="OleFileError: broken directory"):
        extract_text("mail.msg", ole2)


def test_a_stuck_extract_msg_is_stopped(monkeypatch):
    def fake_run(argv, **kwargs):
        raise subprocess.TimeoutExpired(argv, kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(module_util, "find_spec", lambda name: object())
    ole2 = bytes.fromhex("d0cf11e0a1b11ae1") + b"\0" * 64
    with pytest.raises(ExtractError, match=r"did not finish within \d+ seconds"):
        extract_text("mail.msg", ole2)
