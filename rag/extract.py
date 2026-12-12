"""Turn a downloaded file into text plus the structure docling found in it.

Everything is handed to `docling <https://docling-project.github.io/docling/>`_,
which knows the internal structure of Word, OpenDocument, PowerPoint, Excel, HTML,
CSV, LaTeX and mail files, so this module holds no per-format parsers of its own.
Every path returns a ``DoclingDocument``, which is what `rag/chunking.py` hands to
docling's chunker. Three deliberate choices:

* **The bytes are decoded here, the text is parsed by docling.** docling's decoder
  guesses single-byte encodings, so a file saved as cp1250 comes back with garbled
  Polish letters; `_plain()` keeps that under control. The decoded string is then
  parsed by docling's Markdown backend like any other input, so a `.txt` heading or
  a bulleted list is understood as structure. The price is that Markdown joins the
  lines of a paragraph: an address written over four lines is one sentence to the
  chunker. That is accepted in exchange for structure-aware chunks everywhere.
* **The model-free PDF pipeline.** ``NativePdfPipeline`` reads the text stored in a
  PDF with pypdfium2 and runs no layout, table or OCR model, which keeps the image
  small (no PyTorch, no model weights, nothing to download at run time) and a whole
  PDF under a second. The price is a flat reading order: no heading levels and no
  table structure in PDFs. Scanned PDFs still have no text, as before.
* **Text that never was a file** - Paperless-ngx hands over OCR output - goes through
  the same Markdown backend via `parse_text()`, so one chunker serves all three
  sources.

The ``text`` of an `Extracted` is the normalised text of the item: what is hashed for
deduplication and measured against ``MIN_TEXT_CHARS``. Chunks are produced from
``document``, so for a file read by docling the two differ wherever Markdown escapes
or reflows something; the hash only has to be stable for one extraction of one file.
"""

from __future__ import annotations

import io
import logging
import posixpath
import re
import threading
from dataclasses import dataclass
from typing import Any

from .chunking import normalize_text


class ExtractError(Exception):
    """The file cannot be turned into text (wrong type, damaged, no text layer)."""


@dataclass(frozen=True)
class Extracted:
    """An item's text, and the parsed document the chunker works from."""

    text: str
    document: Any  # DoclingDocument


log = logging.getLogger("rag.extract")

# Decoded here rather than by docling, then parsed as Markdown like any other input.
PLAIN_TEXT_EXTENSIONS = frozenset(
    {".txt", ".text", ".log", ".md", ".markdown", ".rst", ".org", ".qmd", ".rmd"}
)

# File types docling is asked to handle, named by their InputFormat value. A name
# whose backend is missing from the image is dropped when the converter is built, so
# a type can be listed here before its dependency is added to requirements.txt.
# "md" is in the list although no file reaches it as a file: `parse_text()` and the
# plain-text path both hand a string to the Markdown backend, which refuses to run
# unless that format is allowed by the converter.
DOCLING_FORMAT_NAMES = ("pdf", "docx", "odt", "ods", "odp", "pptx", "xlsx", "csv", "html", "email", "latex", "md")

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


def extract_text(path: str, data: bytes) -> Extracted:
    """Read one downloaded file: its text, and the document the chunker reads."""
    ext = extension(path)
    try:
        if ext in PLAIN_TEXT_EXTENSIONS:
            return _as_markdown(path, _plain(data))
        return _with_docling(path, data)
    except ExtractError:
        raise
    except Exception as exc:  # docling and its backends raise many different error types
        raise ExtractError(f"cannot read {ext or 'file'}: {_reason(exc)}") from exc


def parse_text(name: str, text: str) -> Extracted:
    """Parse text that never was a file: Paperless-ngx hands over its OCR output.

    It goes through the same Markdown backend as a `.txt` file, so all three kinds
    of input reach the chunker as the same kind of document. Text that is blank -
    Paperless-ngx answers a document with no readable page with an empty string -
    gives an empty result rather than an error: the sync records such an item as
    "without text" instead of counting it as a failure.
    """
    try:
        return _as_markdown(name or "document", text, strict=False)
    except ExtractError:
        raise
    except Exception as exc:
        raise ExtractError(f"cannot read the text of {name or 'this document'}: {_reason(exc)}") from exc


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


def _as_markdown(name: str, text: str, strict: bool = True) -> Extracted:
    """Parse an already-decoded string with docling's Markdown backend."""
    from docling.datamodel.base_models import DocumentStream

    # Not `DocumentConverter.convert_string()`: that one insists on raising, and the
    # reason for a failure belongs in `_failure()` next to the file name. The `.md`
    # suffix is what selects the Markdown backend, whatever the item is really called.
    stream = DocumentStream(name=posixpath.basename(name) + ".md", stream=io.BytesIO(text.encode("utf-8")))
    result = _converter_instance().convert(stream, raises_on_error=False)
    return _finish(name, result, strict=strict)


def _with_docling(path: str, data: bytes) -> Extracted:
    from docling.datamodel.base_models import DocumentStream

    return _finish(
        path,
        _converter_instance().convert(
            DocumentStream(name=posixpath.basename(path), stream=io.BytesIO(data)),
            raises_on_error=False,  # the reasons are collected in result.errors
        ),
    )


def _finish(path: str, result, strict: bool = True) -> Extracted:
    """Check one conversion result and pair the document with its text.

    ``strict`` is switched off only for Paperless-ngx text, where an empty result
    is a fact about the source document rather than a file this stack failed to
    read; there, "nothing came out" stays a skip and not an error.
    """
    from docling.datamodel.base_models import ConversionStatus

    if result.status not in (ConversionStatus.SUCCESS, ConversionStatus.PARTIAL_SUCCESS):
        raise ExtractError(_failure(path, result))

    # Markdown keeps the structure docling found (headings, tables, lists) without
    # its escaping, which would litter the indexed text with backslashes.
    text = normalize_text(result.document.export_to_markdown(escape_html=False, escape_underscores=False))
    if len(text) > MAX_EXTRACT_CHARS:
        raise ExtractError(f"would extract {len(text)} characters, more than the {MAX_EXTRACT_CHARS} limit")
    if not text:
        if not strict:
            return Extracted(text="", document=_empty_document(path))
        if extension(path) == ".pdf":
            raise ExtractError("PDF has no text layer (scanned image); add it to Paperless-ngx for OCR")
        raise ExtractError("no text found in the file")
    return Extracted(text=text, document=result.document)


def _empty_document(name: str) -> Any:
    """A document with no items, for an input that produced no text at all."""
    from docling_core.types.doc import DoclingDocument

    return DoclingDocument(name=posixpath.basename(name))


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
