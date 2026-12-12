"""Text normalisation, hashing, and docling's chunker driven without a tokenizer model.

Two jobs live here. `normalize_text()` and `text_hash()` decide when two items are the
same text, which is the heart of the deduplication cascade. `chunk_document()` turns a
parsed ``DoclingDocument`` into the strings that get embedded, by handing it to
docling's `HybridChunker`.

The chunker normally counts tokens with a Hugging Face tokenizer, which means model
weights downloaded at run time. This module substitutes a tokenizer that estimates the
count from the length of the text instead: nothing is downloaded, no PyTorch and no
``transformers`` are installed, and the only extra dependencies are ``semchunk`` (the
sentence-aware packer) and ``tree-sitter`` (which docling's chunking code imports even
when there are no code blocks in the document).

The trade-off is that ``CHUNK_MAX_TOKENS`` is approximate - about three characters per
token, so 500 of them is roughly 1500 characters - and its value cannot be compared
with a real tokenizer's output. Chunk *boundaries* are unaffected: they still come from
headings, paragraphs, sentences, tables and code blocks, which is what decides whether
a retrieved chunk makes sense on its own.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
import threading
import unicodedata
from typing import Any

log = logging.getLogger("rag.chunking")

# Rough conversion between characters and tokens. Three is a fair average for European
# text; it is used to turn CHUNK_MAX_TOKENS into a length the embedding model accepts.
CHARS_PER_TOKEN = 3.0

_chunkers: dict[int, Any] = {}
_chunkers_lock = threading.Lock()


def normalize_text(text: str) -> str:
    """Canonical form used for hashing and for the stored text.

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


def chunk_document(document: Any, max_tokens: int) -> list[str]:
    """Split a parsed document into the texts that get embedded.

    Every chunk is prefixed with the headings it sits under, by ``contextualize()``:
    "Kocioł / Uruchomienie" in front of a paragraph says what the paragraph is about
    once it is retrieved on its own, far away from its heading.

    Size follows the token budget, shape follows the document: short paragraphs and
    list items are packed together up to the limit, a longer section is cut at sentence
    boundaries, a table split in pieces keeps its header row in each of them, and a
    fenced block of code is kept whole where a smaller cut would work.
    """
    chunker = _chunker(max_tokens)
    out: list[str] = []
    for chunk in chunker.chunk(document):
        text = normalize_text(chunker.contextualize(chunk))
        if text:
            out.append(text)
    log.debug("%s: %d chunk(s)", document.name, len(out))
    return out


def _chunker(max_tokens: int):
    """The `HybridChunker` for one token budget, built on first use.

    Made once per budget rather than once per document: building it pulls in docling's
    chunking machinery, which every item of a sync would otherwise pay for again.
    """
    chunker = _chunkers.get(max_tokens)
    if chunker is None:
        with _chunkers_lock:
            chunker = _chunkers.get(max_tokens)
            if chunker is None:
                chunker = _build_chunker(max_tokens)
                _chunkers[max_tokens] = chunker
    return chunker


def _build_chunker(max_tokens: int):
    """Assemble docling's hybrid chunker around the counting tokenizer.

    Imported inside the function because only the ingester chunks: neither `serve` nor
    `--help` should pay for it, and importing docling's chunking package loads
    ``tree_sitter`` unconditionally.
    """
    from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
    from docling_core.transforms.chunker.tokenizer.base import BaseTokenizer

    class CountingTokenizer(BaseTokenizer):
        """A token budget measured in characters instead of a real vocabulary.

        `get_tokenizer()` hands `semchunk` the callable it uses to measure text, so
        this little class is the only place where the approximation enters.
        """

        max_tokens: int
        chars_per_token: float = CHARS_PER_TOKEN

        def count_tokens(self, text: str) -> int:
            return math.ceil(len(text) / self.chars_per_token)

        def get_max_tokens(self) -> int:
            return self.max_tokens

        def get_tokenizer(self):
            return self.count_tokens

    return HybridChunker(
        tokenizer=CountingTokenizer(max_tokens=max_tokens),
        merge_peers=True,  # several short list items or table rows make one chunk
    )
