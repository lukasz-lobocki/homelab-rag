"""Normalisation, hashing and document-aware chunking.

The chunking tests parse real Markdown with docling - which needs no model, no
network and no database - and then look at the chunks it produces.
"""

from __future__ import annotations

import hashlib

from rag.chunking import chunk_document, normalize_text, text_hash
from rag.extract import parse_text


def chunks(markdown: str, max_tokens: int = 500) -> list[str]:
    """Chunk a snippet the way a sync would chunk an item."""
    return chunk_document(parse_text("dokument.md", markdown).document, max_tokens)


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


# ---- chunking ----------------------------------------------------------------


def test_short_text_stays_one_chunk():
    assert chunks("Jedno zdanie.") == ["Jedno zdanie."]


def test_an_item_without_text_produces_no_chunks():
    assert chunks("") == []
    assert chunks("   \n\n  ") == []


def test_every_heading_above_a_chunk_is_prefixed_to_it():
    """A retrieved chunk has to say what it belongs to; it arrives without its heading."""
    result = chunks("# Kociol\n\n## Uruchomienie\n\nNacisnij zielony przycisk.\n")
    assert len(result) == 1
    assert result[0].splitlines()[:2] == ["Kociol", "Uruchomienie"]
    assert result[0].endswith("Nacisnij zielony przycisk.")


def test_each_section_is_prefixed_with_the_whole_heading_path():
    result = chunks("# Ksiazka\n\n## Rozdzial 1\n\nTresc pierwsza.\n\n## Rozdzial 2\n\nTresc druga.\n", 20)
    assert len(result) == 2
    assert result[0].splitlines()[:2] == ["Ksiazka", "Rozdzial 1"]
    assert result[1].splitlines()[:2] == ["Ksiazka", "Rozdzial 2"]


def test_short_paragraphs_are_packed_into_one_chunk():
    result = chunks("Akapit pierwszy.\n\nAkapit drugi.\n\nAkapit trzeci.\n")
    assert len(result) == 1
    assert "Akapit pierwszy." in result[0] and "Akapit trzeci." in result[0]


def test_long_text_is_cut_at_sentence_boundaries():
    text = "Pierwsze zdanie. Drugie zdanie. Trzecie zdanie. Czwarte zdanie."
    result = chunks(text, 12)
    assert len(result) > 1
    for chunk in result:
        body = chunk.rsplit("\n", 1)[-1]
        assert body.endswith("."), chunk


def test_no_chunk_exceeds_the_token_budget():
    text = "\n\n".join(f"Akapit {i}. " + "lorem ipsum dolor sit amet " * 6 for i in range(30))
    for max_tokens in (50, 150, 500):
        result = chunks(text, max_tokens)
        assert result
        # the budget is kept in characters at three characters per token, plus the
        # breadcrumb of headings, which is not counted against it
        assert max(len(chunk) for chunk in result) <= max_tokens * 3 + 80, max_tokens


def test_everything_survives_the_split():
    text = "\n\n".join(f"Akapit {i}." for i in range(30))
    joined = "\n".join(chunks(text, 40))
    for i in range(30):
        assert f"Akapit {i}." in joined


def test_a_table_keeps_its_header_row_in_every_piece():
    table = "| Czesc | Cena |\n| --- | --- |\n" + "".join(
        f"| Element {i} | {i} zl |\n" for i in range(10)
    )
    result = chunks(f"# Cennik\n\n{table}", 20)
    assert len(result) > 1
    for chunk in result:
        assert "Cena" in chunk, chunk


def test_a_list_of_short_items_becomes_one_chunk():
    result = chunks("# Lista\n\n- mleko\n- chleb\n- bateria\n")
    assert len(result) == 1
    assert all(item in result[0] for item in ("mleko", "chleb", "bateria"))


def test_a_long_code_block_is_cut_between_lines_only():
    code = [f"linia_{i} = {i}" for i in range(20)]
    result = chunks(f"# Skrypt\n\n```python\n{chr(10).join(code)}\n```\n", 60)
    assert len(result) > 1
    for chunk in result:
        for line in chunk.splitlines():
            if line and not line.startswith(("Skrypt", "```")):
                assert line in code, repr(line)


def test_the_default_budget_keeps_chunks_under_the_embedding_limit():
    text = "Zdanie, które jest dość długie i niesie tresc. " * 400
    result = chunks(text)
    assert len(result) > 5
    assert all(len(chunk) <= 500 * 3 + 80 for chunk in result)


def test_chunking_the_same_text_twice_gives_the_same_chunks():
    text = "# Tytul\n\nAkapit.\n\n## Podtytul\n\nDwa zdania. Kolejne zdanie.\n"
    assert chunks(text, 30) == chunks(text, 30)
