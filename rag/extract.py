"""Turn a downloaded file into plain text.

Everything that is not plain text is handed to `docling <https://docling-project.github.io/docling/>`_,
which knows the internal structure of Word, OpenDocument, PowerPoint, Excel, HTML,
CSV, LaTeX and mail files, so this module holds no per-format parsers of its own.
Two deliberate choices:

* **Plain text is read here, not by docling.** docling parses `.txt` as Markdown,
  which joins the lines of a paragraph and turns a leading `-` into a bullet: an
  address written over four lines comes back as one line. Its decoder also guesses
  single-byte encodings, so a file saved as cp1250 comes back with garbled Polish
  letters. Reading those bytes directly keeps both intact.
* **The model-free PDF pipeline.** ``NativePdfPipeline`` reads the text stored in a
  PDF with pypdfium2 and runs no layout, table or OCR model, which keeps the image
  small (no PyTorch, no model weights, nothing to download at run time) and a whole
  PDF under a second. The price is a flat reading order: no heading levels and no
  table structure in PDFs. Scanned PDFs still have no text, as before.
"""

from __future__ import annotations

import io
import logging
import posixpath
import re
import threading


class ExtractError(Exception):
    """The file cannot be turned into text (wrong type, damaged, no text layer)."""


log = logging.getLogger("rag.extract")

# Read as written, with no parser in between. Everything else goes to docling.
PLAIN_TEXT_EXTENSIONS = frozenset(
    {".txt", ".text", ".log", ".md", ".markdown", ".rst", ".org", ".qmd", ".rmd"}
)

# File types docling is asked to handle, named by their InputFormat value. A name
# whose backend is missing from the image is dropped when the converter is built, so
# a type can be listed here before its dependency is added to requirements.txt.
DOCLING_FORMAT_NAMES = ("pdf", "docx", "odt", "ods", "odp", "pptx", "xlsx", "csv", "html", "email", "latex")

# Stop a pathological PDF after this much work. Only a paginated pipeline (PDF)
# enforces it; the other backends parse their whole input in one go.
EXTRACT_TIMEOUT_SECONDS = 120

# Refuse an absurd extraction rather than embedding it. A thousand-page book stays
# well under this; a misread binary or a decompression bomb does not.
MAX_EXTRACT_CHARS = 2_000_000

_converter: object | None = None
_converter_lock = threading.Lock()


def extension(path: str) -> str:
    return posixpath.splitext(path)[1].lower()


def extract_text(path: str, data: bytes) -> str:
    ext = extension(path)
    if ext in PLAIN_TEXT_EXTENSIONS:
        return _plain(data)
    try:
        return _with_docling(path, data)
    except ExtractError:
        raise
    except Exception as exc:  # docling and its backends raise many different error types
        raise ExtractError(f"cannot read {ext or 'file'}: {_reason(exc)}") from exc


# ---- docling ------------------------------------------------------------------


def _converter_instance():
    """The one DocumentConverter for this process, built on first use.

    Building it costs about a second and building one per file would load the same
    backends over and over, so it is cached. It is imported lazily because only the
    ingester extracts files: neither `serve` nor `--help` should pay for it.
    """
    global _converter
    if _converter is None:
        with _converter_lock:
            if _converter is None:
                from docling.datamodel.base_models import InputFormat
                from docling.datamodel.pipeline_options import NativePdfPipelineOptions
                from docling.document_converter import DocumentConverter, NativePdfFormatOption

                # docling logs every recovered byte and prints progress bars; the
                # failures worth seeing reach us as an ExtractError instead.
                logging.getLogger("docling").setLevel(logging.ERROR)

                formats = []
                for name in DOCLING_FORMAT_NAMES:
                    try:
                        formats.append(InputFormat(name))
                    except ValueError:  # renamed or removed in another docling version
                        log.warning("docling has no file format %r; such files will be skipped", name)

                pdf = NativePdfFormatOption(
                    pipeline_options=NativePdfPipelineOptions(document_timeout=EXTRACT_TIMEOUT_SECONDS)
                )
                _converter = DocumentConverter(allowed_formats=formats, format_options={InputFormat.PDF: pdf})
    return _converter


def _with_docling(path: str, data: bytes) -> str:
    from docling.datamodel.base_models import ConversionStatus, DocumentStream

    result = _converter_instance().convert(
        DocumentStream(name=posixpath.basename(path), stream=io.BytesIO(data)),
        raises_on_error=False,  # the reasons are collected in result.errors
    )
    if result.status not in (ConversionStatus.SUCCESS, ConversionStatus.PARTIAL_SUCCESS):
        raise ExtractError(_failure(path, result))

    # Markdown keeps the structure docling found (headings, tables, lists) without
    # its escaping, which would litter the indexed text with backslashes.
    text = result.document.export_to_markdown(escape_html=False, escape_underscores=False)
    if len(text) > MAX_EXTRACT_CHARS:
        raise ExtractError(f"would extract {len(text)} characters, more than the {MAX_EXTRACT_CHARS} limit")
    if not text.strip():
        if extension(path) == ".pdf":
            raise ExtractError("PDF has no text layer (scanned image); add it to Paperless-ngx for OCR")
        raise ExtractError("no text found in the file")
    return text


# What docling's backends say about the frequent causes, reworded into one line that
# says what to do. Matched against the collected error text, first match wins; a
# replacement of None builds its own wording below.
_CAUSES: tuple[tuple[tuple[str, ...], str | None], ...] = (
    (("encrypted and requires a password",), "password-protected PDF"),
    (
        ("package is required", "is required to process", "is required to convert"),
        "the reader for this file type is not installed in the image",
    ),
    (("timeout exceeded", "timed out"), f"reading it took longer than {EXTRACT_TIMEOUT_SECONDS} seconds"),
)


_HASH = re.compile(r"\b[0-9a-fA-F]{16,}\b")


def _tidy(message: str) -> str:
    """Docling quotes the internal hash of the document in nearly every message."""
    return re.sub(r"\s+", " ", _HASH.sub(" ", message)).strip()


def _failure(path: str, result) -> str:
    """One line about why docling produced nothing, shown by `python -m rag skipped`.

    Docling's own wording names its backends and hashes, which is no help next to a
    file name, so the frequent causes get their own sentence and everything else is
    called what it looks like from here. The original text goes to the debug log.
    """
    details = "; ".join(item.error_message for item in result.errors if item.error_message)
    log.debug("%s: docling said: %s", path, _tidy(details)[:500])
    lowered = details.lower()
    for needles, replacement in _CAUSES:
        if any(needle.lower() in lowered for needle in needles):
            return replacement

    ext = extension(path)
    if ext and ext in _readable_extensions():
        return f"damaged or unreadable {ext} file"
    return f"{ext or 'this file type'} is not a type this stack reads"


def _readable_extensions() -> frozenset[str]:
    """Every extension the converter was told to accept, for better error wording."""
    from docling.datamodel.base_models import FormatToExtensions

    allowed = _converter_instance().allowed_formats
    return frozenset(
        "." + suffix.lower() for fmt in allowed for suffix in FormatToExtensions.get(fmt, [])
    )


def _reason(exc: BaseException) -> str:
    """Shortest useful description of an exception, preferring the innermost cause."""
    for candidate in reversed(_chain(exc)):
        text = str(candidate).strip()
        if text:
            return f"{type(candidate).__name__}: {text[:300]}"
    return type(exc).__name__


def _chain(exc: BaseException) -> list[BaseException]:
    chain: list[BaseException] = []
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        chain.append(exc)
        seen.add(id(exc))
        exc = exc.__cause__ or exc.__context__
    return chain


# ---- plain text ---------------------------------------------------------------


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
