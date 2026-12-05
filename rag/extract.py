"""Turn a downloaded Nextcloud file into plain text."""

from __future__ import annotations

import io
import posixpath


class ExtractError(Exception):
    """The file cannot be turned into text (wrong type, damaged, no text layer)."""


def extension(path: str) -> str:
    return posixpath.splitext(path)[1].lower()


def extract_text(path: str, data: bytes) -> str:
    ext = extension(path)
    try:
        if ext == ".pdf":
            return _pdf(data)
        if ext == ".docx":
            return _docx(data)
        if ext == ".odt":
            return _odt(data)
        if ext == ".msg":
            return _msg(data)
        return _plain(data)
    except ExtractError:
        raise
    except Exception as exc:  # parser libraries raise many different error types
        raise ExtractError(f"cannot read {ext or 'file'}: {type(exc).__name__}: {exc}") from exc


_OLE2_SIGNATURE = bytes.fromhex("d0cf11e0a1b11ae1")
MSG_TIMEOUT_SECONDS = 120


def _msg(data: bytes) -> str:
    """Body of an Outlook message, as printed by `python -m extract_msg --dump-stdout <file>`.

    The command prints the message's plain-text body and nothing else: subject,
    sender, recipients, date and attachments are not part of the output.
    """
    import importlib.util
    import os
    import subprocess
    import sys
    import tempfile

    if not data.startswith(_OLE2_SIGNATURE):
        raise ExtractError("not an Outlook .msg file")
    if importlib.util.find_spec("extract_msg") is None:
        raise ExtractError("the extract_msg package is not installed (pip install extract-msg)")

    # The command reads from a path, so the download goes to a private temporary
    # folder. The fixed name keeps characters of the original file name away from it.
    with tempfile.TemporaryDirectory(prefix="rag-msg-") as folder:
        path = os.path.join(folder, "message.msg")
        with open(path, "wb") as handle:
            handle.write(data)
        try:
            result = subprocess.run(
                [sys.executable, "-m", "extract_msg", "--dump-stdout", path],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                cwd=folder,
                env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"},  # UTF-8 output in any locale
                timeout=MSG_TIMEOUT_SECONDS,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise ExtractError(f"extract_msg did not finish within {MSG_TIMEOUT_SECONDS} seconds") from exc

    if result.returncode != 0:
        lines = result.stderr.decode("utf-8", "replace").strip().splitlines()
        reason = lines[-1].strip()[:300] if lines else f"exit code {result.returncode}"
        raise ExtractError(f"extract_msg could not read the message: {reason}")
    text = result.stdout.decode("utf-8", "replace")
    if text.strip() in ("", "None"):  # a message without a body is printed as "None"
        raise ExtractError("extract_msg found no text body in the message")
    return text


def _plain(data: bytes) -> str:
    if data.startswith(b"\xef\xbb\xbf"):
        return data[3:].decode("utf-8", errors="replace")
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", errors="replace")
    if b"\x00" in data[:8192]:
        raise ExtractError("looks like a binary file")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        pass
    try:
        from charset_normalizer import from_bytes

        best = from_bytes(data).best()
        if best is not None:
            return str(best)
    except ImportError:
        pass
    return data.decode("cp1250", errors="replace")


def _pdf(data: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted:
        try:
            if not reader.decrypt(""):
                raise ExtractError("password-protected PDF")
        except ExtractError:
            raise
        except Exception as exc:
            raise ExtractError("password-protected PDF") from exc
    pages = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:  # one unreadable page should not lose the document
            pages.append("")
    text = "\n\n".join(p.strip() for p in pages if p.strip())
    if not text.strip():
        raise ExtractError("PDF has no text layer (scanned image); add it to Paperless-ngx for OCR")
    return text


def _docx(data: bytes) -> str:
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    document = docx.Document(io.BytesIO(data))
    blocks: list[str] = []
    for item in document.iter_inner_content():
        if isinstance(item, Paragraph):
            text = item.text.strip()
            if not text:
                continue
            style = (item.style.name or "") if item.style is not None else ""
            if style.startswith("Heading"):
                level = style.rsplit(" ", 1)[-1]
                text = "#" * (int(level) if level.isdigit() else 1) + " " + text
            elif style == "Title":
                text = "# " + text
            blocks.append(text)
        elif isinstance(item, Table):
            rows = []
            for row in item.rows:
                cells: list[str] = []
                for cell in row.cells:
                    value = cell.text.strip().replace("\n", " ")
                    if not cells or cells[-1] != value:  # merged cells repeat
                        cells.append(value)
                if any(cells):
                    rows.append(" | ".join(cells))
            if rows:
                blocks.append("\n".join(rows))
    return "\n\n".join(blocks)


def _odt(data: bytes) -> str:
    from odf import teletype
    from odf.opendocument import load

    document = load(io.BytesIO(data))
    blocks: list[str] = []

    def walk(node) -> None:
        for child in getattr(node, "childNodes", []):
            name = getattr(child, "qname", None)
            local = name[1] if name else ""
            if local in ("p", "h"):
                text = teletype.extractText(child).strip()
                if text:
                    blocks.append(("# " if local == "h" else "") + text)
            else:
                walk(child)

    walk(document.text)
    return "\n\n".join(blocks)
