"""Text normalisation and paragraph-aware chunking."""

from __future__ import annotations

import hashlib
import re
import unicodedata

# Split levels, coarsest first: blank lines, line breaks, sentence ends, any whitespace.
_LEVELS = [r"\n{2,}", r"\n", r"(?<=[.!?;:])\s+", r"\s+"]


def normalize_text(text: str) -> str:
    """Canonical form used for hashing and chunking.

    Two extractions of the same document that differ only in line endings,
    trailing whitespace or runs of blank lines produce the same result.
    """
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\x00", "")  # PostgreSQL text cannot hold NUL
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\f", "\n\n")
    text = re.sub(r"[ \t\xa0]+\n", "\n", text)  # trailing whitespace; indentation is kept
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def text_hash(normalized: str) -> str:
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _pieces(text: str, size: int, level: int = 0) -> list[str]:
    """Break text into pieces no longer than `size`, cutting at the coarsest boundary that works."""
    if len(text) <= size:
        return [text]
    if level >= len(_LEVELS):
        return [text[i : i + size] for i in range(0, len(text), size)]
    parts = re.split(f"({_LEVELS[level]})", text)
    if len(parts) == 1:
        return _pieces(text, size, level + 1)
    out: list[str] = []
    # re.split with a capture group alternates text, separator, text, ...
    for i in range(0, len(parts), 2):
        piece = parts[i] + (parts[i + 1] if i + 1 < len(parts) else "")
        if not piece:
            continue
        if len(piece) <= size:
            out.append(piece)
        else:
            out.extend(_pieces(piece, size, level + 1))
    return out


def split_text(text: str, size: int = 1500, overlap: int = 200) -> list[str]:
    """Split normalised text into chunks of at most `size` characters.

    Consecutive chunks share up to `overlap` characters, cut at piece
    boundaries, so a sentence that straddles a boundary stays retrievable.
    """
    chunks: list[str] = []
    current: list[str] = []
    length = 0
    for piece in _pieces(text, size):
        if current and length + len(piece) > size:
            chunks.append("".join(current).strip())
            tail: list[str] = []
            tail_len = 0
            for prev in reversed(current):
                if tail_len + len(prev) > overlap:
                    break
                tail.insert(0, prev)
                tail_len += len(prev)
            if tail_len + len(piece) > size:
                tail, tail_len = [], 0
            current, length = tail, tail_len
        current.append(piece)
        length += len(piece)
    if current:
        chunks.append("".join(current).strip())
    return [c for c in chunks if c]
