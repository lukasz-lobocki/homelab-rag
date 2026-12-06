"""Normalisation, hashing and paragraph-aware chunking."""

from __future__ import annotations

import hashlib

from rag.chunking import normalize_text, split_text, text_hash


def test_normalize_text_unifies_line_endings():
    assert normalize_text("a\r\nb\rc") == "a\nb\nc"


def test_normalize_text_keeps_one_blank_line_between_paragraphs():
    assert normalize_text("a\n\n\n\nb") == "a\n\nb"


def test_normalize_text_drops_trailing_whitespace_but_keeps_indentation():
    assert normalize_text("first   \n\tindented\t  \nlast") == "first\n\tindented\nlast"


def test_normalize_text_turns_a_form_feed_into_a_paragraph_break():
    assert normalize_text("page one\x0cpage two") == "page one\n\npage two"


def test_normalize_text_removes_nul_bytes():
    assert normalize_text("a\x00b") == "ab"


def test_normalize_text_composes_unicode_and_strips_ends():
    assert normalize_text("  e\u0301xtra\xa0 ") == "éxtra"


def test_normalize_text_is_idempotent():
    messy = "a  \r\n\r\n\r\nb\x0cc\t \n"
    once = normalize_text(messy)
    assert normalize_text(once) == once


def test_two_extractions_of_one_document_hash_the_same():
    windows = "Tytuł.\r\n\r\nTreść.  \r\n"
    unix = "Tytuł.\n\nTreść."
    assert text_hash(normalize_text(windows)) == text_hash(normalize_text(unix))


def test_text_hash_is_the_sha256_of_the_text():
    assert text_hash("abc") == hashlib.sha256(b"abc").hexdigest()


def test_short_text_stays_one_chunk():
    assert split_text("one sentence") == ["one sentence"]


def test_empty_text_produces_no_chunks():
    assert split_text("") == []
    assert split_text("   \n\n  ") == []


def test_chunks_never_exceed_the_requested_size():
    text = normalize_text("\n\n".join(f"Akapit {i}. " + "lorem ipsum dolor " * 8 for i in range(40)))
    for size in (200, 600, 1500):
        chunks = split_text(text, size, size // 5)
        assert chunks, text
        assert max(len(chunk) for chunk in chunks) <= size


def test_everything_survives_the_split():
    text = normalize_text("\n\n".join(f"Akapit {i}." for i in range(30)))
    joined = " ".join(split_text(text, 120, 30))
    for i in range(30):
        assert f"Akapit {i}." in joined


def test_cuts_happen_at_paragraph_boundaries_when_possible():
    paragraphs = [f"Para {i} " + "x" * 40 for i in range(9)]
    chunks = split_text(normalize_text("\n\n".join(paragraphs)), 200, 0)
    # every chunk is a whole number of paragraphs, none is cut mid-paragraph
    assert all(chunk in "\n\n".join(paragraphs) for chunk in chunks)
    assert [chunk.split("\n\n")[0].rsplit(" ", 1)[0] for chunk in chunks] == ["Para 0", "Para 4", "Para 8"]


def test_sentences_are_not_cut_in_half():
    text = normalize_text("To jest zdanie. " * 12)
    for chunk in split_text(text, 60, 0):
        assert chunk.endswith(".")


def test_consecutive_chunks_share_the_overlap():
    text = normalize_text("aa bb cc dd ee ff gg hh ii jj kk ll mm nn oo pp")
    chunks = split_text(text, 20, 8)
    assert chunks[0] == "aa bb cc dd ee ff"
    assert chunks[1].startswith("ee ff ")
    assert chunks[-1].endswith("oo pp")


def test_overlap_is_dropped_when_it_would_overfill_the_chunk():
    text = normalize_text("One. Two. Three. Four. Five. Six.")
    chunks = split_text(text, 14, 6)
    assert chunks == ["One. Two.", "Two. Three.", "Four. Five.", "Five. Six."]


def test_no_overlap_means_no_repetition():
    text = normalize_text("One. Two. Three. Four. Five. Six.")
    assert split_text(text, 14, 0) == ["One. Two.", "Three. Four.", "Five. Six."]


def test_a_single_long_word_is_cut_hard():
    chunks = split_text("a" * 250, 100, 0)
    assert [len(chunk) for chunk in chunks] == [100, 100, 50]
    assert "".join(chunks) == "a" * 250


def test_a_long_line_without_blanks_falls_back_to_sentences():
    text = "Pierwsze zdanie. Drugie zdanie. Trzecie zdanie. Czwarte zdanie."
    chunks = split_text(text, 40, 0)
    assert chunks == ["Pierwsze zdanie. Drugie zdanie.", "Trzecie zdanie. Czwarte zdanie."]


def test_default_sizes_keep_chunks_within_the_default_budget():
    text = normalize_text("Zdanie, które jest dość długie. " * 400)
    chunks = split_text(text)
    assert len(chunks) > 5
    assert all(len(chunk) <= 1500 for chunk in chunks)
